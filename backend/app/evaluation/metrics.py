"""Evaluation metrics. Each function documents what it measures; validity depends on the data (see VALIDITY)."""
from __future__ import annotations

import numpy as np

VALIDITY = {
    "synthetic": "Synthetic mixtures with known abundances: abundance RMSE is a true accuracy measure.",
    "real": ("Real pixels without abundance ground truth: only reconstruction error, spectral angle and agreement "
             "with FCLS are computed. Low reconstruction error does NOT prove the abundances are correct."),
}


def per_pixel_rmse(Y, Yh):
    return np.sqrt(np.mean((Y - Yh) ** 2, axis=1))


def per_pixel_sam_deg(Y, Yh):
    num = (Y * Yh).sum(1)
    den = np.linalg.norm(Y, axis=1) * np.linalg.norm(Yh, axis=1)
    return np.degrees(np.arccos(np.clip(num / np.maximum(den, 1e-12), -1, 1)))


def reconstruction_metrics(Y, Yh) -> dict:
    r = per_pixel_rmse(Y, Yh); s = per_pixel_sam_deg(Y, Yh)
    return {"rmse": float(np.sqrt(np.mean((Y - Yh) ** 2))), "mse": float(np.mean((Y - Yh) ** 2)),
            "sam_mean_deg": float(s.mean()), "sam_median_deg": float(np.median(s)),
            "pixel_rmse_p95": float(np.percentile(r, 95)), "n_pixels": int(Y.shape[0])}


def abundance_metrics(A_true, A_est, names) -> dict:
    err = A_est - A_true
    return {"abundance_rmse": float(np.sqrt(np.mean(err ** 2))),
            "abundance_mae": float(np.mean(np.abs(err))),
            "per_mineral_rmse": {n: float(np.sqrt(np.mean(err[:, k] ** 2))) for k, n in enumerate(names)}}


def agreement(A1, A2, names, threshold: float = 0.0) -> dict:
    """Agreement between two abundance estimates (e.g. NN vs FCLS). This is NOT accuracy."""
    out = {"abundance_rmse_between": float(np.sqrt(np.mean((A1 - A2) ** 2))),
           "dominant_agreement": float(np.mean(A1.argmax(1) == A2.argmax(1))), "per_mineral": {}}
    for k, n in enumerate(names):
        a, b = A1[:, k], A2[:, k]
        r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else None
        out["per_mineral"][n] = {"pearson_r": r, "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
                                 "mean_1": float(a.mean()), "mean_2": float(b.mean())}
    return out
