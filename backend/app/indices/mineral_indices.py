"""Mineral group indices for multispectral sensors (band ratios). These are INDICES, not abundances.

References (standard ratios in geological remote sensing):
  Sentinel-2: van der Meer et al. (2014) "Potential of ESA's Sentinel-2 for geological applications".
  Landsat OLI: Sabins (1999); Pour & Hashim (2015).
  ASTER: Cudahy (2012) ASTER Geoscience Products; Ninomiya (2003).
"""
from __future__ import annotations

import time

import numpy as np

from app.services import datasets as dss
from app.utils.store import new_id, now_iso, save_npy, write_json

# name -> (formula as text, function of band dict, group description)
INDICES = {
    "sentinel-2": {
        "Ferric iron (Fe3+)": ("B04 / B02", lambda b: b["B04"] / b["B02"], "Iron oxides (hematite, goethite)"),
        "Ferrous iron (Fe2+)": ("B12/B8A + B03/B04", lambda b: b["B12"] / b["B8A"] + b["B03"] / b["B04"],
                                "Ferrous silicates"),
        "Ferric oxides": ("B11 / B8A", lambda b: b["B11"] / b["B8A"], "Ferric oxide content"),
        "Clay / Al-OH (hydroxyl)": ("B11 / B12", lambda b: b["B11"] / b["B12"], "Clays, micas (Al-OH, 2.2 um)"),
        "Gossan": ("B11 / B04", lambda b: b["B11"] / b["B04"], "Oxidised iron caps"),
    },
    "landsat-8/9": {
        "Ferric iron (Fe3+)": ("B4 / B2", lambda b: b["B4"] / b["B2"], "Iron oxides"),
        "Ferrous iron (Fe2+)": ("B6 / B5", lambda b: b["B6"] / b["B5"], "Ferrous minerals"),
        "Clay / Al-OH (hydroxyl)": ("B6 / B7", lambda b: b["B6"] / b["B7"], "Clays, micas, carbonates (OH)"),
        "Gossan": ("B6 / B4", lambda b: b["B6"] / b["B4"], "Oxidised iron caps"),
    },
    "aster": {
        "Ferric iron (Fe3+)": ("B2 / B1", lambda b: b["B2"] / b["B1"], "Ferric iron"),
        "Ferrous iron (Fe2+)": ("B5/B3N + B1/B2", lambda b: b["B5"] / b["B3N"] + b["B1"] / b["B2"], "Ferrous iron"),
        "Clay / Al-OH": ("(B5 + B7) / B6", lambda b: (b["B5"] + b["B7"]) / b["B6"], "Al-OH group content"),
        "Carbonate / Mg-OH": ("(B6 + B9) / (B7 + B8)", lambda b: (b["B6"] + b["B9"]) / (b["B7"] + b["B8"]),
                              "Carbonates, chlorite, epidote"),
        "Kaolin group": ("B7 / B5", lambda b: b["B7"] / b["B5"], "Kaolinite group"),
        "Gossan": ("B4 / B2", lambda b: b["B4"] / b["B2"], "Oxidised iron caps"),
    },
}
SWIR_ASTER = {"B4", "B5", "B6", "B7", "B8", "B9"}


def sensor_key(sensor: str) -> str | None:
    s = sensor.lower()
    if "sentinel" in s:
        return "sentinel-2"
    if "landsat" in s:
        return "landsat-8/9"
    if "aster" in s:
        return "aster"
    return None


def compute_indices(ds_id: str, progress=None) -> dict:
    progress = progress or (lambda **kw: None)
    t0 = time.time()
    ds = dss.get_meta(ds_id)
    key = sensor_key(ds["sensor"])
    if key is None or not ds.get("band_names"):
        raise ValueError(f"Mineral indices are defined for Sentinel-2, Landsat 8/9 and ASTER; dataset sensor is "
                         f"'{ds['sensor']}'.")
    cube = dss.load_cube(ds_id); mask = dss.load_mask(ds_id); valid = mask == 0
    bands = {n: np.asarray(cube[..., i], np.float64) for i, n in enumerate(ds["band_names"])}
    out, info, skipped = [], [], []
    for name, (formula, fn, desc) in INDICES[key].items():
        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                v = fn(bands)
        except KeyError as e:
            skipped.append({"index": name, "reason": f"band {e.args[0]} unavailable (e.g. ASTER SWIR after 2008)"})
            continue
        v = np.where(valid & np.isfinite(v), v, np.nan).astype(np.float32)
        out.append(v)
        vv = v[np.isfinite(v)]
        info.append({"name": name, "formula": formula, "description": desc,
                     "p02": float(np.percentile(vv, 2)) if vv.size else None,
                     "p98": float(np.percentile(vv, 98)) if vv.size else None,
                     "mean": float(vv.mean()) if vv.size else None})
        progress(pct=100 * len(out) / len(INDICES[key]), message=name)
    if not out:
        raise ValueError("No index could be computed.")
    rid = new_id("idx")
    from app.inference.unmix import result_dir
    d = result_dir(rid); d.mkdir(parents=True)
    save_npy(d / "indices.npy", np.stack(out, axis=2))
    save_npy(d / "valid.npy", valid)
    meta = {"id": rid, "type": "indices", "created": now_iso(), "dataset_id": ds_id, "dataset_name": ds["name"],
            "dataset_kind": ds["kind"], "sensor": ds["sensor"], "platform": ds["platform"], "indices": info,
            "skipped": skipped, "rows": ds["rows"], "cols": ds["cols"], "valid_pixels": int(valid.sum()),
            "crs_wkt": ds.get("crs_wkt"), "transform": ds.get("transform"), "bounds_wgs84": ds.get("bounds_wgs84"),
            "georeferenced": ds.get("georeferenced", False), "runtime_s": time.time() - t0,
            "note": ("Band-ratio mineral group INDICES (relative, unitless). They are not mineral abundances: "
                     f"{ds['sensor']} has too few bands to unmix individual minerals.")}
    write_json(d / "meta.json", meta)
    return meta
