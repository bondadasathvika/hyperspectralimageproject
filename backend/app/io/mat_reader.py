"""Readers for MATLAB files: the Cuprite benchmark and generic hyperspectral MAT cubes."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

from app.core.logging import get_logger
from app.io.scene import RawScene

log = get_logger("io.mat")

CUPRITE_DATA = "Cuprite_data_R188.mat"
CUPRITE_GT = "Cuprite_GT_nEnd12.mat"


class DatasetValidationError(ValueError):
    pass


@dataclass
class CupriteLibrary:
    names: list[str]              # 12 mineral names
    wavelengths_um: np.ndarray    # (224,) full AVIRIS wavelength grid (not monotonic at spectrometer overlaps)
    M_full: np.ndarray            # (224, 12)
    select_idx0: np.ndarray       # (188,) 0-based indices of the selected bands
    M_aligned: np.ndarray         # (188, 12) = M_full[select_idx0]


def _scalar(v) -> int:
    return int(np.asarray(v).ravel()[0])


def _clean_name(raw) -> str:
    s = raw
    while isinstance(s, np.ndarray):
        s = s.ravel()[0] if s.size else ""
    s = str(s)
    s = re.sub(r"^#\d+\s*", "", s).strip()
    return s.replace("_", " ")


def load_cuprite_library(gt_path: Path) -> CupriteLibrary:
    g = sio.loadmat(str(gt_path))
    for k in ("M", "waveLength", "slctBnds", "nEnd", "cood"):
        if k not in g:
            raise DatasetValidationError(f"{gt_path.name}: missing variable '{k}'")
    M = np.asarray(g["M"], dtype=np.float64)
    wl = np.asarray(g["waveLength"], dtype=np.float64).ravel()
    sel = np.asarray(g["slctBnds"]).ravel().astype(int)
    n_end = _scalar(g["nEnd"])
    names = [_clean_name(c) for c in np.asarray(g["cood"]).ravel()]
    if M.shape != (wl.size, n_end):
        raise DatasetValidationError(f"M shape {M.shape} inconsistent with {wl.size} wavelengths x {n_end} endmembers")
    if len(names) != n_end:
        raise DatasetValidationError(f"{len(names)} names for {n_end} endmembers")
    if sel.min() < 1 or sel.max() > wl.size:
        raise DatasetValidationError("slctBnds out of range (expected 1-based MATLAB indices)")
    idx0 = sel - 1
    return CupriteLibrary(names=names, wavelengths_um=wl, M_full=M, select_idx0=idx0, M_aligned=M[idx0, :])


def load_cuprite(cuprite_dir: Path) -> tuple[RawScene, CupriteLibrary]:
    """Load and validate the Cuprite benchmark. The original files are opened read-only and never modified."""
    data_path = cuprite_dir / CUPRITE_DATA
    gt_path = cuprite_dir / CUPRITE_GT
    for p in (data_path, gt_path):
        if not p.exists():
            raise FileNotFoundError(f"Cuprite file not found: {p}")
    d = sio.loadmat(str(data_path))
    for k in ("Y", "SlectBands", "nRow", "nCol", "nBand"):
        if k not in d:
            raise DatasetValidationError(f"{data_path.name}: missing variable '{k}'")
    Y = np.asarray(d["Y"])
    n_row, n_col, n_band = _scalar(d["nRow"]), _scalar(d["nCol"]), _scalar(d["nBand"])
    sel = np.asarray(d["SlectBands"]).ravel().astype(int)
    lib = load_cuprite_library(gt_path)
    msgs: list[str] = []

    if Y.shape != (n_band, n_row * n_col):
        raise DatasetValidationError(f"Y shape {Y.shape} != (nBand={n_band}, nRow*nCol={n_row * n_col})")
    if sel.size != n_band:
        raise DatasetValidationError(f"SlectBands has {sel.size} entries but nBand={n_band}")
    if not np.array_equal(sel, lib.select_idx0 + 1):
        raise DatasetValidationError("SlectBands (data file) != slctBnds (ground-truth file)")
    msgs.append(f"Validated Y {Y.shape} {Y.dtype}; image {n_row} rows x {n_col} cols = {n_row * n_col} pixels; {n_band} bands.")
    msgs.append("SlectBands == slctBnds (1-based AVIRIS indices 3..220); converted to 0-based for alignment.")
    msgs.append(f"Endmember matrix M {lib.M_full.shape} aligned to {lib.M_aligned.shape} via M[slctBnds-1].")

    # MATLAB stores pixels column-major: pixel p -> (row = p % nRow, col = p // nRow).
    raw = Y.T.reshape(n_row, n_col, n_band, order="F")
    cube = raw.astype(np.float32) / 10000.0
    msgs.append("Reshaped with MATLAB column-major order (order='F') to (rows, cols, bands); divided by 10,000 to reflectance.")

    wl = lib.wavelengths_um[lib.select_idx0]
    nonmono = np.nonzero(np.diff(wl) <= 0)[0]
    if nonmono.size:
        pairs = ", ".join(f"{wl[i]:.4f}->{wl[i + 1]:.4f} um" for i in nonmono)
        msgs.append(f"Note: band order is not strictly increasing in wavelength at AVIRIS spectrometer overlaps ({pairs}). "
                    "Band order is preserved; charts sort by wavelength.")

    scene = RawScene(
        cube=cube, wavelengths_um=wl.astype(np.float64), sensor="AVIRIS (Cuprite benchmark)",
        sensor_type="hyperspectral", platform="airborne", fwhm_um=None,
        nodata=np.zeros((n_row, n_col), bool), provider_bad_bands=np.zeros(n_band, bool), keep_all_bands=True,
        acquisition_date="1997 (AVIRIS Cuprite, NV)", log=msgs,
        extra={"raw_dn_stats": {"median": float(np.median(Y)), "max": int(Y.max()), "min": int(Y.min())},
               "aviris_band_indices_1based": sel.tolist()},
    )
    for m in msgs:
        log.info(m)
    return scene, lib


def load_generic_mat(path: Path) -> RawScene:
    """Generic hyperspectral MAT: either a 3-D cube variable (rows, cols, bands) or Y (bands x pixels) + nRow/nCol,
    plus a wavelength vector (variable name containing 'wave' or 'wl', in um or nm)."""
    d = {k: v for k, v in sio.loadmat(str(path)).items() if not k.startswith("__")}
    wl = None
    for k, v in d.items():
        if re.search(r"wave|^wl", k, re.I) and np.asarray(v).size > 3:
            wl = np.asarray(v, dtype=np.float64).ravel()
    if wl is None:
        raise DatasetValidationError("MAT file has no wavelength vector (variable name containing 'wave' or 'wl').")
    if np.nanmedian(wl) > 100:
        wl = wl / 1000.0
    cube = None
    if "Y" in d and "nRow" in d and "nCol" in d:
        Y = np.asarray(d["Y"]); r, c = _scalar(d["nRow"]), _scalar(d["nCol"])
        cube = Y.T.reshape(r, c, Y.shape[0], order="F")
    else:
        for k, v in d.items():
            if np.asarray(v).ndim == 3:
                cube = np.asarray(v)
                if cube.shape[2] != wl.size and cube.shape[0] == wl.size:
                    cube = np.moveaxis(cube, 0, -1)
                break
    if cube is None:
        raise DatasetValidationError("MAT file has neither a 3-D cube nor Y + nRow + nCol.")
    cube = cube.astype(np.float32)
    if cube.shape[2] != wl.size:
        raise DatasetValidationError(f"Cube has {cube.shape[2]} bands but {wl.size} wavelengths.")
    msgs = [f"Generic MAT cube {cube.shape}."]
    if np.nanpercentile(cube, 99) > 100:
        cube /= 10000.0
        msgs.append("Values > 100 detected: assumed reflectance x 10,000 and divided by 10,000.")
    return RawScene(cube=cube, wavelengths_um=wl, sensor="generic-hyperspectral", sensor_type="hyperspectral",
                    platform="unknown", log=msgs)
