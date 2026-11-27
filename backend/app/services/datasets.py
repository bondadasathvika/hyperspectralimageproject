"""Dataset registry: every ingested scene is preprocessed once and stored on disk as
uploads/<id>/{cube.npy, mask.npy, ndvi.npy, meta.json}. Cubes are memory-mapped when read."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from app.core import config
from app.core.logging import get_logger
from app.io import geo
from app.io.mat_reader import load_cuprite
from app.io.scene import RawScene
from app.io.sensors import MIN_BANDS_FOR_UNMIXING
from app.preprocessing.pipeline import MASK_CODES, preprocess
from app.utils.store import load_npy, new_id, now_iso, read_json, safe_id, save_npy, write_json

log = get_logger("datasets")
CUPRITE_ID = "cuprite-benchmark"


class NotFound(KeyError):
    pass


def ds_dir(ds_id: str) -> Path:
    return config.UPLOAD_DIR / safe_id(ds_id)


def _mask_counts(mask: np.ndarray) -> dict:
    u, c = np.unique(mask, return_counts=True)
    return {MASK_CODES.get(int(k), str(k)): int(v) for k, v in zip(u, c)}


def _resolution(transform, crs_wkt):
    if transform is None:
        return None
    a, b, _, d, e, _ = transform
    from pyproj import CRS
    unit = "degree" if crs_wkt and CRS.from_user_input(crs_wkt).is_geographic else "m"
    return {"x": abs(a), "y": abs(e), "unit": unit}


def save_scene(scene: RawScene, name: str, kind: str, ds_id: str | None = None, extra: dict | None = None,
               ndvi_threshold: float | None = None) -> dict:
    p = preprocess(scene, ndvi_threshold=ndvi_threshold)
    ds_id = ds_id or new_id("ds")
    d = ds_dir(ds_id)
    d.mkdir(parents=True, exist_ok=True)
    save_npy(d / "cube.npy", p.cube.astype(np.float32))
    save_npy(d / "mask.npy", p.mask)
    if p.ndvi is not None:
        save_npy(d / "ndvi.npy", p.ndvi)
    rows, cols, nb = p.cube.shape
    valid = p.mask == 0
    stats = {}
    if valid.any():
        sample = p.cube[valid]
        stats = {"reflectance_median": float(np.nanmedian(sample)), "reflectance_p01": float(np.nanpercentile(sample, 1)),
                 "reflectance_p99": float(np.nanpercentile(sample, 99))}
    allowed = scene.sensor_type == "hyperspectral" and nb >= MIN_BANDS_FOR_UNMIXING
    meta = {
        "id": ds_id, "name": name, "kind": kind, "sensor": scene.sensor, "sensor_type": scene.sensor_type,
        "platform": scene.platform, "rows": rows, "cols": cols, "bands": nb,
        "original_bands": int(scene.cube.shape[2]),
        "wavelengths_um": p.wavelengths_um.tolist(),
        "fwhm_um": None if p.fwhm_um is None else p.fwhm_um.tolist(),
        "band_names": p.band_names, "removed_bands": p.removed_bands,
        "source_band_idx": p.kept_band_idx.tolist(),
        "crs_wkt": scene.crs_wkt, "transform": list(scene.transform) if scene.transform else None,
        "georeferenced": bool(scene.crs_wkt and scene.transform),
        "bounds_wgs84": geo.wgs84_bounds(scene.crs_wkt, scene.transform, rows, cols),
        "resolution": _resolution(scene.transform, scene.crs_wkt),
        "acquisition_date": scene.acquisition_date, "created": now_iso(),
        "preprocessing_log": p.log, "mask_codes": MASK_CODES, "mask_counts": _mask_counts(p.mask),
        "valid_pixels": int(valid.sum()), "stats": stats,
        "unmixing_allowed": allowed,
        "unmixing_note": None if allowed else (
            f"{scene.sensor} is multispectral with {nb} bands: a 12-mineral unmixing is not physically identifiable. "
            "Use mineral group indices instead." if scene.sensor_type == "multispectral"
            else f"Only {nb} valid bands (< {MIN_BANDS_FOR_UNMIXING}); unmixing disabled."),
        "is_cuprite_benchmark": False, "parent_id": None, "extra": scene.extra,
    }
    meta.update(extra or {})
    write_json(d / "meta.json", meta)
    log.info(f"Saved dataset {ds_id}: {rows}x{cols}x{nb}, {meta['valid_pixels']} valid pixels.")
    return meta


def load_cuprite_sample(force: bool = False) -> dict:
    d = ds_dir(CUPRITE_ID)
    if (d / "meta.json").exists() and not force:
        return get_meta(CUPRITE_ID)
    scene, lib = load_cuprite(config.CUPRITE_DIR)
    return save_scene(scene, "Cuprite (AVIRIS benchmark)", "benchmark", ds_id=CUPRITE_ID, extra={
        "is_cuprite_benchmark": True,
        "notes": ("Cuprite, Nevada. AVIRIS AIRBORNE scene (not satellite) used as the development and validation "
                  "benchmark. No georeferencing is included in the benchmark files. The 12 endmembers are reference "
                  "signatures, not pixel labels; no per-pixel abundance ground truth exists."),
        "library_names": lib.names,
    })


def list_datasets() -> list[dict]:
    out = []
    for p in sorted(config.UPLOAD_DIR.glob("*/meta.json")):
        try:
            m = read_json(p)
            out.append({k: m.get(k) for k in ("id", "name", "kind", "sensor", "sensor_type", "platform", "rows",
                                                "cols", "bands", "valid_pixels", "georeferenced", "created",
                                                "unmixing_allowed", "parent_id")})
        except Exception as e:  # pragma: no cover
            log.warning(f"Skipping unreadable dataset {p.parent.name}: {e}")
    return sorted(out, key=lambda m: m.get("created") or "", reverse=True)


def get_meta(ds_id: str) -> dict:
    p = ds_dir(ds_id) / "meta.json"
    if not p.exists():
        raise NotFound(f"Dataset '{ds_id}' not found")
    return read_json(p)


def load_cube(ds_id: str, mmap: bool = True) -> np.ndarray:
    return load_npy(ds_dir(ds_id) / "cube.npy", mmap)


def load_mask(ds_id: str) -> np.ndarray:
    return load_npy(ds_dir(ds_id) / "mask.npy", mmap=False)


def load_ndvi(ds_id: str):
    p = ds_dir(ds_id) / "ndvi.npy"
    return load_npy(p, mmap=False) if p.exists() else None


def delete_dataset(ds_id: str) -> None:
    shutil.rmtree(ds_dir(ds_id), ignore_errors=True)


def crop_aoi(ds_id: str, pixel_window=None, bbox_lonlat=None, geojson=None, name: str | None = None) -> dict:
    """Create a child dataset cropped to an AOI given as a pixel window (row0,row1,col0,col1),
    a WGS84 bbox (min_lon,min_lat,max_lon,max_lat) or a WGS84 GeoJSON geometry."""
    meta = get_meta(ds_id)
    rows, cols = meta["rows"], meta["cols"]
    crs, t = meta.get("crs_wkt"), meta.get("transform")
    poly = None
    if geojson is not None:
        from shapely.geometry import shape
        g = geojson.get("geometry", geojson)
        b = shape(g).bounds
        r0, r1, c0, c1 = geo.bbox_to_window(crs, t, rows, cols, b)
        poly = geo.polygon_mask(crs, t, rows, cols, g)[r0:r1, c0:c1]
    elif bbox_lonlat is not None:
        r0, r1, c0, c1 = geo.bbox_to_window(crs, t, rows, cols, bbox_lonlat)
    elif pixel_window is not None:
        r0, r1, c0, c1 = [int(v) for v in pixel_window]
        r0, c0 = max(0, r0), max(0, c0); r1, c1 = min(rows, r1), min(cols, c1)
        if r1 - r0 < 2 or c1 - c0 < 2:
            raise ValueError("AOI window is empty or smaller than 2x2 pixels.")
    else:
        raise ValueError("Provide pixel_window, bbox_lonlat or geojson.")
    cube = load_cube(ds_id)[r0:r1, c0:c1, :]
    mask = load_mask(ds_id)[r0:r1, c0:c1].copy()
    if poly is not None:
        mask[(~poly) & (mask == 0)] = 7
    new_t = geo.window_transform(t, r0, c0) if t else None
    nid = new_id("aoi")
    d = ds_dir(nid); d.mkdir(parents=True)
    save_npy(d / "cube.npy", np.asarray(cube, np.float32))
    save_npy(d / "mask.npy", mask)
    nd = load_ndvi(ds_id)
    if nd is not None:
        save_npy(d / "ndvi.npy", nd[r0:r1, c0:c1])
    m = dict(meta)
    m.update({"id": nid, "name": name or f"{meta['name']} AOI [{r0}:{r1}, {c0}:{c1}]", "parent_id": ds_id,
              "rows": r1 - r0, "cols": c1 - c0, "transform": list(new_t) if new_t else None,
              "bounds_wgs84": geo.wgs84_bounds(crs, new_t, r1 - r0, c1 - c0), "created": now_iso(),
              "aoi_window": [r0, r1, c0, c1], "mask_counts": _mask_counts(mask), "valid_pixels": int((mask == 0).sum()),
              "preprocessing_log": meta["preprocessing_log"] + [
                  f"AOI crop of {ds_id}: rows {r0}:{r1}, cols {c0}:{c1}" + (" with polygon mask." if poly is not None else ".")]})
    write_json(d / "meta.json", m)
    return m
