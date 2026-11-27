"""Synthetic mixture generator for supervised pre-training and for evaluation with known abundances."""
from __future__ import annotations

import numpy as np


def mix(M: np.ndarray, A: np.ndarray, rng: np.random.Generator, snr_db=(20.0, 40.0), brightness=(1.0, 1.0),
        bilinear_max: float = 0.0):
    """Mix endmembers M (B x K) with abundances A (N x K).

    y = s * (M a + g * sum_{i<j} a_i a_j (m_i * m_j)) + n
      s ~ U(brightness)   per-pixel illumination / topographic scaling
      g ~ U(0, bilinear_max)  Fan bilinear term for mild non-linearity
      n ~ N(0, sigma^2)   with sigma set from a per-pixel SNR ~ U(snr_db); snr_db=None -> noise free
    Returns (Y_noisy, Y_clean_linear_scaled, s).
    """
    N = A.shape[0]
    lin = A @ M.T
    y = lin.copy()
    if bilinear_max > 0:
        g = rng.uniform(0, bilinear_max, size=(N, 1))
        bil = 0.5 * (lin ** 2 - (A ** 2) @ (M ** 2).T)          # = sum_{i<j} a_i a_j m_i m_j
        y = y + g * bil
    s = rng.uniform(brightness[0], brightness[1], size=(N, 1))
    y = y * s
    clean_lin = lin * s
    if snr_db is not None:
        snr = rng.uniform(snr_db[0], snr_db[1], size=(N, 1))
        sigma = np.sqrt((y ** 2).mean(1, keepdims=True) / 10 ** (snr / 10))
        y = y + rng.normal(size=y.shape) * sigma
    return y.astype(np.float32), clean_lin.astype(np.float32), s.astype(np.float32)


def sample_abundances(N: int, K: int, rng: np.random.Generator, alpha: float = 0.3, max_active: int | None = 4):
    """Sparse abundances: choose up to `max_active` minerals per pixel, Dirichlet(alpha) weights (alpha < 1 -> sparse).
    A fraction of pure pixels is included so that every endmember is represented."""
    A = np.zeros((N, K), np.float64)
    kmax = K if max_active is None else min(max_active, K)
    n_active = rng.integers(1, kmax + 1, size=N)
    for i in range(N):
        idx = rng.choice(K, n_active[i], replace=False)
        A[i, idx] = rng.dirichlet(np.full(n_active[i], alpha)) if n_active[i] > 1 else 1.0
    return A.astype(np.float32)


def make_synthetic(M, N, seed, alpha=0.3, max_active=4, snr_db=(20, 40), brightness=(1.0, 1.0), bilinear_max=0.0):
    rng = np.random.default_rng(seed)
    A = sample_abundances(N, M.shape[1], rng, alpha, max_active)
    Y, Yc, s = mix(M, A, rng, snr_db, brightness, bilinear_max)
    return Y, A, Yc, s
