"""Preprocessing: bad-band removal, outlier handling and cloud / water / vegetation masks.

Every rule is explicit and its effect is logged into the dataset metadata.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.core import config
from app.io.scene import RawScene

# Mask codes stored in mask.npy (uint8). 0 = valid pixel used for unmixing.
MASK_CODES = {0: "valid", 1: "no data", 2: "cloud", 3: "cloud shadow", 4: "water", 5: "vegetation (NDVI)",
              6: "invalid spectrum", 7: "outside AOI polygon", 8: "saturated"}

PHYS_MIN, PHYS_MAX = 0.0, 1.5          # physically plausible surface reflectance range
BAND_INVALID_FRAC = 0.01                # drop a band if > 1 % of its valid-pixel values are out of range
PIXEL_INVALID_FRAC = 0.10               # mark a pixel invalid if > 10 % of its kept bands are out of range


@dataclass
class Processed:
    cube: np.ndarray                    # (rows, cols, kept_bands) float32
    wavelengths_um: np.ndarray
    fwhm_um: np.ndarray | None
    band_names: list[str] | None
    kept_band_idx: np.ndarray           # indices into the reader's band list
    removed_bands: list[dict]           # [{index, wavelength_um, reason}]
    mask: np.ndarray                    # (rows, cols) uint8 codes
    ndvi: np.ndarray | None
    log: list[str] = field(default_factory=list)


def _band_idx(wl: np.ndarray, target_um: float, tol: float = 0.06):
    i = int(np.argmin(np.abs(wl - target_um)))
    return i if abs(wl[i] - target_um) <= tol else None


def compute_ndvi(cube: np.ndarray, wl: np.ndarray):
    r, n = _band_idx(wl, 0.665), _band_idx(wl, 0.860)
    if r is None or n is None:
        return None
    red, nir = cube[..., r].astype(np.float64), cube[..., n].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((nir - red) / (nir + red)).astype(np.float32)


def compute_ndwi(cube: np.ndarray, wl: np.ndarray):
    g, n = _band_idx(wl, 0.560), _band_idx(wl, 0.860)
    if g is None or n is None:
        return None
    gr, nir = cube[..., g].astype(np.float64), cube[..., n].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((gr - nir) / (gr + nir)).astype(np.float32)


def preprocess(scene: RawScene, ndvi_threshold: float | None = None, ndwi_threshold: float | None = None) -> Processed:
    ndvi_t = config.NDVI_THRESHOLD if ndvi_threshold is None else ndvi_threshold
    ndwi_t = config.NDWI_THRESHOLD if ndwi_threshold is None else ndwi_threshold
    cube = scene.cube
    rows, cols, nb = cube.shape
    wl = np.asarray(scene.wavelengths_um, float)
    log = list(scene.log)
    removed: list[dict] = []
    keep = np.ones(nb, bool)

    def drop(i, reason):
        if keep[i]:
            keep[i] = False
            removed.append({"index": int(i), "wavelength_um": float(wl[i]), "reason": reason})

    if scene.provider_bad_bands is not None:
        for i in np.nonzero(scene.provider_bad_bands)[0]:
            drop(i, "flagged bad by provider")
    if scene.sensor_type == "hyperspectral" and not scene.keep_all_bands:
        for i in range(nb):
            if wl[i] < config.MIN_WAVELENGTH_UM:
                drop(i, f"below {config.MIN_WAVELENGTH_UM} um")
            for lo, hi in config.BAD_BAND_RANGES_UM:
                if lo <= wl[i] <= hi:
                    drop(i, "water absorption / low SNR" if hi < 5 else "beyond 2.45 um (low SNR)")
        log.append(f"Bad-band rule: removed bands in {config.BAD_BAND_RANGES_UM} um and < {config.MIN_WAVELENGTH_UM} um.")
    elif scene.keep_all_bands:
        log.append("Benchmark band selection used as provided (water-absorption bands already removed by the dataset authors).")

    nodata = scene.nodata if scene.nodata is not None else np.zeros((rows, cols), bool)
    nodata = nodata | np.all(~np.isfinite(cube), axis=2)
    data_px = ~nodata

    # Outlier rule (per band): fraction of out-of-range / non-finite values among data pixels.
    if data_px.any():
        for i in np.nonzero(keep)[0]:
            v = cube[..., i][data_px]
            bad = ~np.isfinite(v) | (v < PHYS_MIN) | (v > PHYS_MAX)
            frac = float(bad.mean())
            if frac > BAND_INVALID_FRAC:
                drop(i, f"outliers: {int(bad.sum())} values ({100 * frac:.1f} %) outside [{PHYS_MIN}, {PHYS_MAX}] "
                        f"(max {float(np.nanmax(v)):.3f})")
                log.append(f"Band {i} ({wl[i]:.4f} um) dropped: {int(bad.sum())} of {v.size} values outside the "
                           f"physical range [{PHYS_MIN}, {PHYS_MAX}] (> {100 * BAND_INVALID_FRAC:.0f} % rule).")

    kidx = np.nonzero(keep)[0]
    out = np.ascontiguousarray(cube[..., kidx], dtype=np.float32)
    mask = np.zeros((rows, cols), np.uint8)
    mask[nodata] = 1

    # Remaining isolated outliers: pixel invalid if > 10 % of bands bad, otherwise clip and log.
    bad = ~np.isfinite(out) | (out < PHYS_MIN) | (out > PHYS_MAX)
    bad[nodata] = False
    frac_px = bad.mean(axis=2)
    inval = (frac_px > PIXEL_INVALID_FRAC) & (mask == 0)
    mask[inval] = 6
    n_clip = int(bad[~inval & ~nodata].sum())
    if n_clip:
        np.clip(out, PHYS_MIN, PHYS_MAX, out=out)
        out[~np.isfinite(out)] = 0
        log.append(f"Clipped {n_clip} isolated out-of-range values to [{PHYS_MIN}, {PHYS_MAX}].")
    if inval.any():
        log.append(f"{int(inval.sum())} pixels marked invalid (> {100 * PIXEL_INVALID_FRAC:.0f} % bands out of range).")
    out[mask == 1] = np.nan

    # Provider quality masks.
    code = {"cloud": 2, "shadow": 3, "water": 4, "saturated": 8}
    for name, m in scene.quality_masks.items():
        c = code.get(name)
        if c is None or m is None:
            continue
        sel = m & (mask == 0)
        mask[sel] = c
        log.append(f"Provider mask '{name}': {int(sel.sum())} pixels masked.")

    wl_k = wl[kidx]
    ndvi = compute_ndvi(out, wl_k)
    if ndvi is not None:
        veg = (ndvi > ndvi_t) & (mask == 0)
        mask[veg] = 5
        log.append(f"Vegetation mask NDVI > {ndvi_t}: {int(veg.sum())} pixels.")
    else:
        log.append("NDVI not computed (no red/NIR bands).")
    if "water" not in scene.quality_masks:
        ndwi = compute_ndwi(out, wl_k)
        if ndwi is not None:
            wat = (ndwi > ndwi_t) & (mask == 0)
            mask[wat] = 4
            log.append(f"Water mask NDWI > {ndwi_t}: {int(wat.sum())} pixels.")
    log.append(f"Kept {kidx.size} of {nb} bands; {int((mask == 0).sum())} of {rows * cols} pixels valid for unmixing.")

    return Processed(cube=out, wavelengths_um=wl_k,
                     fwhm_um=None if scene.fwhm_um is None else np.asarray(scene.fwhm_um, float)[kidx],
                     band_names=None if scene.band_names is None else [scene.band_names[i] for i in kidx],
                     kept_band_idx=kidx, removed_bands=removed, mask=mask, ndvi=ndvi, log=log)
