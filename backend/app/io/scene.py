"""In-memory container returned by every reader before it is persisted to disk."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class RawScene:
    cube: np.ndarray                      # (rows, cols, bands) float32 surface reflectance (scale/offset applied)
    wavelengths_um: np.ndarray            # (bands,) band centre wavelengths in micrometres
    sensor: str                           # e.g. "AVIRIS (Cuprite benchmark)", "EMIT", "Sentinel-2"
    sensor_type: str                      # "hyperspectral" | "multispectral"
    platform: str                         # "airborne" | "satellite" | "synthetic"
    fwhm_um: np.ndarray | None = None     # (bands,) FWHM in micrometres, None if unknown
    band_names: list[str] | None = None
    crs_wkt: str | None = None
    transform: tuple | None = None        # rasterio Affine as 6-tuple (a, b, c, d, e, f)
    nodata: np.ndarray | None = None      # (rows, cols) bool, True = no data / fill
    quality_masks: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (rows, cols) bool
    provider_bad_bands: np.ndarray | None = None  # (bands,) bool, True = flagged bad by provider
    keep_all_bands: bool = False          # True = provider band selection is authoritative (Cuprite benchmark)
    acquisition_date: str | None = None
    log: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self):
        return self.cube.shape
