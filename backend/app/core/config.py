"""Central configuration. Values can be overridden with environment variables prefixed HM_."""
from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = BACKEND_DIR.parent


def _env(name: str, default):
    v = os.environ.get(f"HM_{name}")
    if v is None:
        return default
    return type(default)(v) if not isinstance(default, Path) else Path(v)


DATASET_DIR: Path = _env("DATASET_DIR", PROJECT_DIR / "dataset")
CUPRITE_DIR: Path = _env("CUPRITE_DIR", DATASET_DIR / "Cuprite")
LIBRARY_DIR: Path = _env("LIBRARY_DIR", DATASET_DIR / "spectral_library")
UPLOAD_DIR: Path = _env("UPLOAD_DIR", BACKEND_DIR / "uploads")
MODEL_DIR: Path = _env("MODEL_DIR", BACKEND_DIR / "saved_models")
RESULT_DIR: Path = _env("RESULT_DIR", BACKEND_DIR / "results")

MAX_UPLOAD_MB: int = _env("MAX_UPLOAD_MB", 8192)
# Default NDVI threshold above which pixels are treated as vegetation and masked.
NDVI_THRESHOLD: float = _env("NDVI_THRESHOLD", 0.3)
# Default NDWI threshold above which pixels are treated as open water.
NDWI_THRESHOLD: float = _env("NDWI_THRESHOLD", 0.3)
# Max centre-wavelength difference (nm) for a model to be considered compatible with a scene.
WL_TOLERANCE_NM: float = _env("WL_TOLERANCE_NM", 1.0)
# Pixels per batch during inference.
INFER_BATCH: int = _env("INFER_BATCH", 8192)
CORS_ORIGINS = os.environ.get("HM_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")

# Water-absorption / noisy regions removed from hyperspectral sensors (micrometres).
BAD_BAND_RANGES_UM = [(1.34, 1.45), (1.79, 1.96), (2.45, 9.99)]
MIN_WAVELENGTH_UM = 0.40

for d in (UPLOAD_DIR, MODEL_DIR, RESULT_DIR, LIBRARY_DIR):
    d.mkdir(parents=True, exist_ok=True)
