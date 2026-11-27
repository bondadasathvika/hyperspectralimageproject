"""Read access to stored results (abundance maps, indices, evaluation, pixel queries)."""
from __future__ import annotations

import numpy as np

from app.core import config
from app.inference.unmix import result_dir
from app.io.geo import pixel_to_lonlat
from app.utils.store import load_npy, read_json


def get_meta(rid: str) -> dict:
    p = result_dir(rid) / "meta.json"
    if not p.exists():
        raise KeyError(f"Result '{rid}' not found")
    return read_json(p)


def get_evaluation(rid: str) -> dict:
    p = result_dir(rid) / "evaluation.json"
    if not p.exists():
        raise KeyError(f"Result '{rid}' has no evaluation (indices results are not evaluated).")
    return read_json(p)


def arr(rid: str, name: str, mmap=True):
    p = result_dir(rid) / f"{name}.npy"
    if not p.exists():
        raise KeyError(f"Array '{name}' not available for result '{rid}'")
    return load_npy(p, mmap)


def list_results() -> list[dict]:
    out = []
    for p in config.RESULT_DIR.glob("*/meta.json"):
        m = read_json(p)
        out.append({k: m.get(k) for k in ("id", "type", "created", "dataset_id", "dataset_name", "sensor", "model_id",
                                            "model_name", "architecture", "valid_pixels")})
    return sorted(out, key=lambda m: m["created"], reverse=True)


def _f(x):
    x = float(x)
    return x if np.isfinite(x) else None


def pixel(rid: str, row: int, col: int) -> dict:
    m = get_meta(rid)
    if not (0 <= row < m["rows"] and 0 <= col < m["cols"]):
        raise IndexError(f"Pixel ({row}, {col}) outside image {m['rows']}x{m['cols']}")
    valid = bool(arr(rid, "valid")[row, col])
    ll = pixel_to_lonlat(m.get("crs_wkt"), m.get("transform"), row, col)
    out = {"row": row, "col": col, "valid": valid, "lon": ll[0] if ll else None, "lat": ll[1] if ll else None}
    if m["type"] == "indices":
        v = arr(rid, "indices")[row, col]
        out["indices"] = {i["name"]: _f(x) for i, x in zip(m["indices"], v)}
        return out
    names = m["endmember_names"]
    a = np.asarray(arr(rid, "abundances_nn")[row, col])
    out["abundances_nn"] = {n: _f(x) for n, x in zip(names, a)}
    f = None
    try:
        f = np.asarray(arr(rid, "abundances_fcls")[row, col])
        out["abundances_fcls"] = {n: _f(x) for n, x in zip(names, f)}
    except KeyError:
        out["abundances_fcls"] = None
    try:
        fs = np.asarray(arr(rid, "abundances_sfcls")[row, col])
        out["abundances_sfcls"] = {n: _f(x) for n, x in zip(names, fs)}
    except KeyError:
        out["abundances_sfcls"] = None
    out["rmse_nn"] = _f(arr(rid, "rmse_nn")[row, col])
    out["sam_nn_deg"] = _f(arr(rid, "sam_nn")[row, col])
    if valid:
        from app.services import datasets as dss
        y = np.asarray(dss.load_cube(m["dataset_id"])[row, col], float)
        E = np.asarray(arr(rid, "endmembers", False), float)
        yh = E @ np.nan_to_num(a)
        if m.get("has_scale"):
            yh = yh * float(arr(rid, "scale_nn")[row, col])
        out["observed"] = y.tolist()
        out["reconstructed_nn"] = yh.tolist()
        if f is not None:
            out["reconstructed_fcls"] = (E @ np.nan_to_num(f)).tolist()
        out["wavelengths_um"] = m["wavelengths_um"]
    return out
