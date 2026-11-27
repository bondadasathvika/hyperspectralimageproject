"""Mineral spectral library: Cuprite endmembers (default) + user-loaded USGS splib07 / CSV spectra."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.core import config
from app.io.mat_reader import CUPRITE_GT, load_cuprite_library
from app.spectral.resample import estimate_fwhm, gaussian_resample, sort_unique

USGS_DELETED = -1.0e30   # splib07 uses -1.23e34 for deleted channels


@dataclass
class LibrarySpectrum:
    name: str
    source: str
    wavelengths_um: np.ndarray
    reflectance: np.ndarray
    group: str = ""

    def to_dict(self):
        wl, r = sort_unique(self.wavelengths_um, self.reflectance)
        return {"name": self.name, "source": self.source, "group": self.group,
                "wavelengths_um": wl.tolist(), "reflectance": r.tolist()}


@lru_cache(maxsize=1)
def cuprite_library():
    return load_cuprite_library(config.CUPRITE_DIR / CUPRITE_GT)


def cuprite_spectra() -> list[LibrarySpectrum]:
    lib = cuprite_library()
    return [LibrarySpectrum(n, "Cuprite GT (AVIRIS-convolved USGS signatures, 224 bands)", lib.wavelengths_um,
                            lib.M_full[:, i], "cuprite") for i, n in enumerate(lib.names)]


def _user_dir() -> Path:
    d = config.LIBRARY_DIR / "user"
    d.mkdir(parents=True, exist_ok=True)
    return d


def user_spectra() -> list[LibrarySpectrum]:
    out = []
    for p in sorted(_user_dir().glob("*.json")):
        d = json.loads(p.read_text())
        out.append(LibrarySpectrum(d["name"], d["source"], np.asarray(d["wavelengths_um"]),
                                   np.asarray(d["reflectance"]), "user"))
    return out


def all_spectra() -> list[LibrarySpectrum]:
    return cuprite_spectra() + user_spectra()


def get_spectra(names: list[str] | None) -> list[LibrarySpectrum]:
    lib = {s.name: s for s in all_spectra()}
    if not names:
        return cuprite_spectra()
    missing = [n for n in names if n not in lib]
    if missing:
        raise KeyError(f"Unknown library spectra: {missing}")
    return [lib[n] for n in names]


def parse_usgs_or_csv(spec_text: str, wl_text: str | None = None, name: str | None = None) -> LibrarySpectrum:
    """Parse a USGS splib07 ASCII spectrum (one value per line after a header line, wavelengths in a separate
    file) or a two-column text/CSV file (wavelength, reflectance; wavelength in um or nm)."""
    lines = [ln.strip() for ln in spec_text.strip().splitlines() if ln.strip()]
    header = lines[0]
    nums = lambda ln: re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ln)  # noqa: E731
    two_col = sum(len(nums(ln)) >= 2 for ln in lines[1:]) > 0.9 * (len(lines) - 1)
    if two_col and wl_text is None:
        start = 0 if len(nums(lines[0])) >= 2 and not re.search(r"[A-Za-z]{3,}", lines[0]) else 1
        arr = np.array([[float(x) for x in nums(ln)[:2]] for ln in lines[start:]])
        wl, r = arr[:, 0], arr[:, 1]
        src = "user CSV"
        nm = name or (header if start == 1 else "user spectrum")
    else:
        if wl_text is None:
            raise ValueError("USGS splib07 spectrum needs its wavelength file (e.g. splib07a_Wavelengths_*.txt).")
        r = np.array([float(nums(ln)[0]) for ln in lines[1:] if nums(ln)])
        wl_lines = [ln for ln in wl_text.strip().splitlines() if ln.strip()]
        wl = np.array([float(nums(ln)[0]) for ln in wl_lines[1:] if nums(ln)])
        if wl.size != r.size:
            raise ValueError(f"Spectrum has {r.size} channels but wavelength file has {wl.size}.")
        src = "USGS Spectral Library v7"
        m = re.search(r"Record=\d+:\s*(.+?)\s{2,}|Record=\d+:\s*(\S+(?:\s\S+)*)", header)
        nm = name or (m.group(1) or m.group(2) if m else header)
    r = np.where(r < USGS_DELETED, np.nan, r)
    if np.nanmedian(wl) > 100:
        wl = wl / 1000.0
    if np.nanmax(r) > 2:
        r = r / 100.0 if np.nanmax(r) <= 100 else r / 10000.0
    ok = np.isfinite(r)
    if ok.sum() < 10:
        raise ValueError("Spectrum has fewer than 10 valid channels.")
    return LibrarySpectrum(nm.strip(), src, wl[ok], r[ok], "user")


def save_user_spectrum(s: LibrarySpectrum) -> None:
    if s.name in {c.name for c in cuprite_spectra()}:
        raise ValueError(f"'{s.name}' clashes with a Cuprite endmember name.")
    fn = re.sub(r"[^A-Za-z0-9_.-]+", "_", s.name)[:80] + ".json"
    (_user_dir() / fn).write_text(json.dumps(s.to_dict()))


@dataclass
class EndmemberSet:
    names: list[str]
    M: np.ndarray            # (bands, K) on the dataset's kept bands
    method: str
    coverage_ok: bool
    details: list[str]


def endmembers_for_dataset(meta: dict, names: list[str] | None = None) -> EndmemberSet:
    """Build the endmember matrix on a dataset's kept bands.

    Cuprite benchmark: exact band-index alignment M[slctBnds-1] (same sensor), then the dataset's dropped bands
    are removed. Other sensors: Gaussian SRF resampling with each band's centre and FWHM."""
    spectra = get_spectra(names)
    wl = np.asarray(meta["wavelengths_um"], float)
    details = []
    if meta.get("is_cuprite_benchmark") and all(s.group == "cuprite" for s in spectra):
        lib = cuprite_library()
        orig_idx = np.asarray(meta["source_band_idx"], int)       # indices into the 188 selected bands
        cols = [lib.names.index(s.name) for s in spectra]
        M = lib.M_aligned[orig_idx][:, cols]
        details.append(f"Band-index alignment M[slctBnds-1] -> {lib.M_aligned.shape}; kept {orig_idx.size} bands "
                       "after preprocessing.")
        return EndmemberSet([s.name for s in spectra], M, "index-alignment (same sensor)", True, details)
    fwhm = meta.get("fwhm_um")
    if fwhm is None:
        fwhm = estimate_fwhm(wl)
        details.append("Product has no FWHM: assumed FWHM = band spacing.")
    fwhm = np.asarray(fwhm, float)
    cols, ok = [], True
    for s in spectra:
        r, cov = gaussian_resample(s.wavelengths_um, s.reflectance, wl, fwhm)
        if np.isnan(r).any():
            ok = False
            details.append(f"{s.name}: library does not cover {int(np.isnan(r).sum())} sensor bands "
                           f"({wl[np.isnan(r)].min():.3f}-{wl[np.isnan(r)].max():.3f} um).")
        cols.append(r)
    M = np.stack(cols, axis=1)
    details.append("Gaussian SRF resampling using each band's centre wavelength and FWHM.")
    return EndmemberSet([s.name for s in spectra], M, "gaussian-srf", ok, details)


def spectral_angle_matrix(M: np.ndarray) -> np.ndarray:
    """Pairwise spectral angle (degrees) between columns of M."""
    Mn = M / np.linalg.norm(M, axis=0, keepdims=True)
    c = np.clip(Mn.T @ Mn, -1.0, 1.0)
    return np.degrees(np.arccos(c))
