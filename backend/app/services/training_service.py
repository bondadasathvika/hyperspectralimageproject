"""Glue between datasets, the spectral library and the trainer."""
from __future__ import annotations

from dataclasses import fields

import numpy as np

from app.core import config
from app.services import datasets as dss
from app.spectral.library import endmembers_for_dataset
from app.training.checkpoint import load_meta, save_checkpoint
from app.training.trainer import TrainConfig, train
from app.utils.store import new_id, read_json


def make_config(params: dict) -> TrainConfig:
    allowed = {f.name for f in fields(TrainConfig)}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown training parameters: {sorted(unknown)}")
    return TrainConfig(**params)


def train_on_dataset(ds_id: str, params: dict, minerals: list[str] | None = None, name: str | None = None,
                     progress=None, should_stop=lambda: False) -> dict:
    ds = dss.get_meta(ds_id)
    if not ds.get("unmixing_allowed"):
        raise ValueError(ds.get("unmixing_note") or "Unmixing not allowed for this dataset.")
    em = endmembers_for_dataset(ds, minerals)
    if not em.coverage_ok:
        raise ValueError("Library spectra do not cover all sensor bands: " + "; ".join(em.details))
    cfg = make_config(params)
    cube = np.asarray(dss.load_cube(ds_id), np.float32)
    valid = dss.load_mask(ds_id) == 0
    model, info = train(cfg, em.M, em.names, cube, valid, progress=progress, should_stop=should_stop)
    mid = new_id("model")
    meta = save_checkpoint(model, mid, name or f"{cfg.architecture.upper()} on {ds['name']}", ds, em.names, em.M,
                           em.method, info)
    return {"model_id": mid, "name": meta["name"]}


def list_models() -> list[dict]:
    out = []
    for p in config.MODEL_DIR.glob("*/meta.json"):
        m = read_json(p)
        se = (m.get("training") or {}).get("synthetic_eval") or {}
        lv = next((x for x in se.get("levels", []) if x["snr_db"] == 30.0), None)
        out.append({k: m.get(k) for k in ("id", "name", "created", "architecture", "sensor", "n_bands", "n_endmembers",
                                            "trained_on_dataset", "trained_on_dataset_name", "endmember_names",
                                            "learnable_endmembers")} |
                   {"synthetic_abundance_rmse_30db": lv["nn"]["abundance_rmse"] if lv else None,
                    "device": (m.get("training") or {}).get("device"),
                    "epochs": len((m.get("training") or {}).get("history", []))})
    return sorted(out, key=lambda m: m["created"], reverse=True)


def get_model(mid: str) -> dict:
    return load_meta(mid)
