"""Batched inference on a stored dataset + FCLS baseline + evaluation; results saved to results/<id>/."""
from __future__ import annotations

import time

import numpy as np
import torch

from app.core import config
from app.evaluation import metrics as mt
from app.evaluation.baselines import fcls, sam_classify, scaled_fcls
from app.services import datasets as dss
from app.training.checkpoint import check_compatible, load_model
from app.training.trainer import pick_device, predict
from app.utils.store import new_id, now_iso, save_npy, write_json


def result_dir(rid: str):
    from app.utils.store import safe_id
    return config.RESULT_DIR / safe_id(rid)


def _to_map(values: np.ndarray, valid: np.ndarray, fill=np.nan) -> np.ndarray:
    shape = valid.shape + values.shape[1:]
    out = np.full(shape, fill, dtype=np.float32)
    out[valid] = values
    return out


def run_unmixing(ds_id: str, model_id: str, dominant_threshold: float = 0.3, sam_threshold_deg: float = 10.0,
                 run_fcls: bool = True, device: str = "auto", progress=None) -> dict:
    progress = progress or (lambda **kw: None)
    t0 = time.time()
    ds = dss.get_meta(ds_id)
    dev = pick_device(device)
    model, mm = load_model(model_id, dev)
    check_compatible(mm, ds)
    names = mm["endmember_names"]
    cube = dss.load_cube(ds_id)
    mask = dss.load_mask(ds_id)
    valid = mask == 0
    if not valid.any():
        raise ValueError("Dataset has no valid pixels after masking.")
    progress(pct=5, message="Reading valid pixels")
    Y = np.asarray(cube[valid], np.float32)
    N = Y.shape[0]

    # Neural network, batched.
    A_parts, Yh_parts, S_parts = [], [], []
    bs = config.INFER_BATCH
    for i in range(0, N, bs):
        a, yh, s = predict(model, Y[i:i + bs], dev, bs)
        A_parts.append(a); Yh_parts.append(yh)
        if s is not None:
            S_parts.append(s)
        progress(pct=5 + 35 * min(1.0, (i + bs) / N), message=f"Neural network: {min(i + bs, N)}/{N} pixels")
    A_nn = np.concatenate(A_parts); Yh_nn = np.concatenate(Yh_parts)
    S = np.concatenate(S_parts) if S_parts else None
    E = model.decoder.endmembers().detach().cpu().numpy()

    rid = new_id("res")
    d = result_dir(rid); d.mkdir(parents=True)
    save_npy(d / "abundances_nn.npy", _to_map(A_nn, valid))
    save_npy(d / "valid.npy", valid)
    save_npy(d / "rmse_nn.npy", _to_map(mt.per_pixel_rmse(Y, Yh_nn), valid))
    save_npy(d / "sam_nn.npy", _to_map(mt.per_pixel_sam_deg(Y, Yh_nn), valid))
    save_npy(d / "endmembers.npy", E)
    if S is not None:
        save_npy(d / "scale_nn.npy", _to_map(S, valid))

    evaluation = {
        "dataset_kind": ds["kind"], "dataset_platform": ds["platform"], "validity": mt.VALIDITY["real"],
        "nn": {**mt.reconstruction_metrics(Y, Yh_nn), "label": f"Neural network on {ds['name']} (all valid pixels)"},
    }
    # Dominant mineral and SAM classification.
    dom = np.where(A_nn.max(1) >= dominant_threshold, A_nn.argmax(1), -2)
    lab = np.full(valid.shape, -1, np.int16); lab[valid] = dom
    save_npy(d / "dominant_nn.npy", lab)
    sam_idx, sam_ang = sam_classify(Y, E)
    sl = np.full(valid.shape, -1, np.int16); sl[valid] = np.where(sam_ang <= sam_threshold_deg, sam_idx, -2)
    save_npy(d / "sam_class.npy", sl)

    if run_fcls:
        progress(pct=42, message="FCLS baseline")
        A_f = fcls(Y, E, progress=lambda f: progress(pct=42 + 25 * f, message=f"FCLS: {int(f * N)}/{N} pixels"))
        Yh_f = A_f @ E.T
        save_npy(d / "abundances_fcls.npy", _to_map(A_f, valid))
        save_npy(d / "rmse_fcls.npy", _to_map(mt.per_pixel_rmse(Y, Yh_f), valid))
        save_npy(d / "sam_fcls.npy", _to_map(mt.per_pixel_sam_deg(Y, Yh_f), valid))
        domf = np.where(A_f.max(1) >= dominant_threshold, A_f.argmax(1), -2)
        lf = np.full(valid.shape, -1, np.int16); lf[valid] = domf
        save_npy(d / "dominant_fcls.npy", lf)
        evaluation["fcls"] = {**mt.reconstruction_metrics(Y, Yh_f), "label": f"FCLS on {ds['name']} (all valid pixels)"}
        evaluation["agreement_nn_vs_fcls"] = mt.agreement(A_nn, A_f, names)
        evaluation["agreement_nn_vs_fcls"]["note"] = "Agreement between two estimators, not accuracy."
        A_s, s_s = scaled_fcls(Y, E, progress=lambda f: progress(pct=67 + 25 * f,
                                                                 message=f"Scaled FCLS: {int(f * N)}/{N} pixels"))
        Yh_s = (A_s @ E.T) * s_s[:, None]
        save_npy(d / "abundances_sfcls.npy", _to_map(A_s, valid))
        save_npy(d / "rmse_sfcls.npy", _to_map(mt.per_pixel_rmse(Y, Yh_s), valid))
        save_npy(d / "sam_sfcls.npy", _to_map(mt.per_pixel_sam_deg(Y, Yh_s), valid))
        doms = np.where(A_s.max(1) >= dominant_threshold, A_s.argmax(1), -2)
        ls_ = np.full(valid.shape, -1, np.int16); ls_[valid] = doms
        save_npy(d / "dominant_sfcls.npy", ls_)
        evaluation["fcls_scaled"] = {**mt.reconstruction_metrics(Y, Yh_s),
                                     "label": f"Scaled FCLS (FCLS + per-pixel brightness) on {ds['name']}"}
        evaluation["agreement_nn_vs_fcls_scaled"] = mt.agreement(A_nn, A_s, names)
        evaluation["agreement_nn_vs_fcls_scaled"]["note"] = "Agreement between two estimators, not accuracy."
    evaluation["sam_classification"] = {
        "threshold_deg": sam_threshold_deg,
        "class_fraction": {n: float(np.mean(sl[valid] == k)) for k, n in enumerate(names)},
        "unclassified_fraction": float(np.mean(sl[valid] == -2)),
        "agreement_with_nn_dominant": float(np.mean(sam_idx == A_nn.argmax(1))),
    }
    evaluation["per_mineral_mean_abundance_nn"] = {n: float(A_nn[:, k].mean()) for k, n in enumerate(names)}
    evaluation["dominant_fraction_nn"] = {n: float(np.mean(dom == k)) for k, n in enumerate(names)}
    evaluation["dominant_unclassified_nn"] = float(np.mean(dom == -2))
    evaluation["sum_to_one_max_dev"] = float(np.abs(A_nn.sum(1) - 1).max())
    evaluation["min_abundance"] = float(A_nn.min())
    evaluation["synthetic_from_model"] = mm["training"].get("synthetic_eval")
    evaluation["model_real_validation"] = mm["training"].get("real_validation")

    meta = {
        "id": rid, "type": "unmixing", "created": now_iso(), "dataset_id": ds_id, "dataset_name": ds["name"],
        "dataset_kind": ds["kind"], "sensor": ds["sensor"], "platform": ds["platform"], "model_id": model_id,
        "model_name": mm["name"], "architecture": mm["architecture"], "endmember_names": names,
        "rows": ds["rows"], "cols": ds["cols"], "valid_pixels": int(N), "crs_wkt": ds.get("crs_wkt"),
        "transform": ds.get("transform"), "bounds_wgs84": ds.get("bounds_wgs84"),
        "georeferenced": ds.get("georeferenced", False), "wavelengths_um": ds["wavelengths_um"],
        "dominant_threshold": dominant_threshold, "fcls_run": run_fcls, "device": str(dev),
        "has_scale": S is not None, "runtime_s": time.time() - t0,
    }
    write_json(d / "meta.json", meta)
    write_json(d / "evaluation.json", evaluation)
    progress(pct=100, message="Done")
    return meta
