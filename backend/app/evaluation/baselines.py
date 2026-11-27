"""Classical unmixing baselines: FCLS, NNLS and SAM classification."""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def fcls(Y: np.ndarray, M: np.ndarray, delta: float = 1e3, progress=None) -> np.ndarray:
    """Fully Constrained Least Squares (Heinz & Chang, 2001).

    Sum-to-one is enforced by augmenting the system with a heavily weighted row of ones and solving the
    non-negative least squares problem  min || [M; delta 1^T] a - [y; delta] ||,  a >= 0.
    Y: (N, B), M: (B, K) -> A: (N, K).
    """
    Y = np.asarray(Y, np.float64); M = np.asarray(M, np.float64)
    N, K = Y.shape[0], M.shape[1]
    Ma = np.vstack([M, delta * np.ones((1, K))])
    A = np.zeros((N, K))
    yb = np.empty(M.shape[0] + 1); yb[-1] = delta
    step = max(1, N // 50)
    for i in range(N):
        yb[:-1] = Y[i]
        A[i], _ = nnls(Ma, yb, maxiter=50 * K)
        if progress and i % step == 0:
            progress(i / N)
    return A.astype(np.float32)


def nnls_unmix(Y: np.ndarray, M: np.ndarray, progress=None) -> np.ndarray:
    """Non-negative least squares (no sum-to-one)."""
    Y = np.asarray(Y, np.float64); M = np.asarray(M, np.float64)
    out = np.zeros((Y.shape[0], M.shape[1]))
    step = max(1, Y.shape[0] // 50)
    for i, y in enumerate(Y):
        out[i] = nnls(M, y, maxiter=50 * M.shape[1])[0]
        if progress and i % step == 0:
            progress(i / Y.shape[0])
    return out.astype(np.float32)


def scaled_fcls(Y: np.ndarray, M: np.ndarray, progress=None):
    """FCLS with a free per-pixel brightness scale: y ~ s * M a, a >= 0, sum a = 1, s > 0.
    Solved exactly via NNLS x = s * a, then s = sum(x), a = x / s. Returns (A, s)."""
    X = nnls_unmix(Y, M, progress)
    s = X.sum(1)
    A = np.where(s[:, None] > 1e-12, X / np.maximum(s[:, None], 1e-12), 1.0 / M.shape[1])
    return A.astype(np.float32), s.astype(np.float32)


def sam_classify(Y: np.ndarray, M: np.ndarray):
    """Return (index of closest endmember, angle in degrees) per pixel."""
    Yn = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
    Mn = M / np.linalg.norm(M, axis=0, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(Yn @ Mn, -1, 1)))
    return ang.argmin(1), ang.min(1)
