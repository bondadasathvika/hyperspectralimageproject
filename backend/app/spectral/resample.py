"""Spectral resampling of library spectra to a sensor's bands using Gaussian spectral response functions."""
from __future__ import annotations

import numpy as np

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))   # 1 / 2.3548


def sort_unique(wl: np.ndarray, refl: np.ndarray):
    """Sort by wavelength and average duplicate wavelengths (e.g. AVIRIS spectrometer overlaps).
    Non-finite reflectances are dropped."""
    wl = np.asarray(wl, float).ravel(); refl = np.asarray(refl, float).ravel()
    ok = np.isfinite(wl) & np.isfinite(refl)
    wl, refl = wl[ok], refl[ok]
    order = np.argsort(wl, kind="stable")
    wl, refl = wl[order], refl[order]
    u, inv = np.unique(wl, return_inverse=True)
    if u.size == wl.size:
        return wl, refl
    out = np.bincount(inv, weights=refl) / np.bincount(inv)
    return u, out


def gaussian_resample(lib_wl, lib_refl, centers_um, fwhm_um, n_samples: int = 61, min_coverage: float = 0.5):
    """Convolve a library spectrum with Gaussian SRFs (centre, FWHM per band).

    Returns (resampled (bands,), coverage (bands,)). Bands whose SRF is covered by the library for less than
    `min_coverage` of its weight are returned as NaN; partially covered edge bands use the covered weights only.
    """
    wl, r = sort_unique(lib_wl, lib_refl)
    centers = np.asarray(centers_um, float); fwhm = np.asarray(fwhm_um, float)
    sig = fwhm * FWHM_TO_SIGMA
    out = np.full(centers.size, np.nan); cov = np.zeros(centers.size)
    t = np.linspace(-3.0, 3.0, n_samples)
    g = np.exp(-0.5 * t ** 2)
    for i, (c, s) in enumerate(zip(centers, sig)):
        x = c + t * s
        inside = (x >= wl[0]) & (x <= wl[-1])
        cov[i] = g[inside].sum() / g.sum()
        if cov[i] >= min_coverage:
            out[i] = np.sum(g[inside] * np.interp(x[inside], wl, r)) / g[inside].sum()
    return out, cov


def srf_resample(lib_wl, lib_refl, srf_wl, srf_matrix):
    """Resample with provider-supplied SRFs: srf_matrix (bands, len(srf_wl)) sampled on srf_wl (um)."""
    wl, r = sort_unique(lib_wl, lib_refl)
    srf_wl = np.asarray(srf_wl, float)
    rr = np.interp(srf_wl, wl, r, left=np.nan, right=np.nan)
    S = np.asarray(srf_matrix, float)
    ok = np.isfinite(rr)
    num = (S[:, ok] * rr[ok]).sum(1)
    den = S[:, ok].sum(1)
    cov = den / np.maximum(S.sum(1), 1e-12)
    out = np.where(cov > 0.9, num / np.maximum(den, 1e-12), np.nan)
    return out, cov


def estimate_fwhm(centers_um) -> np.ndarray:
    """Fallback when a product has no FWHM: assume FWHM = local band spacing."""
    c = np.asarray(centers_um, float)
    order = np.argsort(c)
    cs = c[order]
    d = np.gradient(cs) if cs.size > 1 else np.array([0.01])
    f = np.empty_like(c); f[order] = np.abs(d)
    return np.maximum(f, 1e-4)
