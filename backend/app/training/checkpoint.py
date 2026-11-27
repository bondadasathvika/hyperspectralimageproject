"""Checkpoint save / load with sensor compatibility checks."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import torch

from app.core import config
from app.models.networks import UnmixingAutoencoder
from app.utils.store import read_json, safe_id, write_json


class IncompatibleModel(ValueError):
    pass


def model_dir(model_id: str):
    return config.MODEL_DIR / safe_id(model_id)


def save_checkpoint(model: UnmixingAutoencoder, model_id: str, name: str, ds_meta: dict | None,
                    endmember_names: list[str], M: np.ndarray, endmember_method: str, info: dict) -> dict:
    d = model_dir(model_id)
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": model_id, "name": name, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "architecture": model.architecture, "n_bands": model.n_bands, "n_endmembers": model.n_end,
        "sensor": ds_meta["sensor"] if ds_meta else None, "sensor_type": ds_meta["sensor_type"] if ds_meta else None,
        "trained_on_dataset": ds_meta["id"] if ds_meta else None,
        "trained_on_dataset_name": ds_meta["name"] if ds_meta else None,
        "wavelengths_um": ds_meta["wavelengths_um"] if ds_meta else None,
        "fwhm_um": ds_meta.get("fwhm_um") if ds_meta else None,
        "endmember_names": endmember_names, "endmember_matrix": np.asarray(M).tolist(),
        "endmember_method": endmember_method,
        "learnable_endmembers": model.decoder.learnable, "scale_head": model.scale_head is not None,
        "normalisation": {"mu": model.mu.cpu().numpy().tolist(), "sd": model.sd.cpu().numpy().tolist(),
                          "source": info.get("normalisation_source")},
        "hyperparameters": info["config"], "training": {k: v for k, v in info.items() if k != "config"},
        "torch_version": torch.__version__,
    }
    torch.save({"state_dict": model.state_dict(), "meta": meta}, d / "model.pt")
    write_json(d / "meta.json", meta)
    return meta


def load_meta(model_id: str) -> dict:
    p = model_dir(model_id) / "meta.json"
    if not p.exists():
        raise KeyError(f"Model '{model_id}' not found")
    return read_json(p)


def load_model(model_id: str, device="cpu") -> tuple[UnmixingAutoencoder, dict]:
    ck = torch.load(model_dir(model_id) / "model.pt", map_location=device, weights_only=False)
    meta = ck["meta"]
    M = torch.tensor(meta["endmember_matrix"], dtype=torch.float32)
    model = UnmixingAutoencoder(M, meta["architecture"], meta["learnable_endmembers"], meta["scale_head"],
                                meta["hyperparameters"].get("dropout", 0.1))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, meta


def check_compatible(model_meta: dict, ds_meta: dict) -> None:
    """Raise IncompatibleModel if the model cannot be applied to the dataset."""
    if not ds_meta.get("unmixing_allowed"):
        raise IncompatibleModel(ds_meta.get("unmixing_note") or "Unmixing is not allowed for this dataset.")
    nb_m, nb_d = model_meta["n_bands"], ds_meta["bands"]
    if nb_m != nb_d:
        raise IncompatibleModel(f"Model expects {nb_m} bands ({model_meta.get('sensor')}) but dataset has {nb_d} "
                                f"({ds_meta.get('sensor')}). Train a model for this sensor.")
    wm, wd = model_meta.get("wavelengths_um"), ds_meta.get("wavelengths_um")
    if wm is not None and wd is not None:
        diff_nm = float(np.max(np.abs(np.asarray(wm) - np.asarray(wd)))) * 1000
        if diff_nm > config.WL_TOLERANCE_NM:
            raise IncompatibleModel(f"Band centres differ by up to {diff_nm:.1f} nm (> {config.WL_TOLERANCE_NM} nm): "
                                    f"model trained for {model_meta.get('sensor')}, dataset is {ds_meta.get('sensor')}.")
