"""Pydantic request / response schemas."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: str
    torch_version: str
    cuda_available: bool
    device: str
    gpu_name: str | None = None
    cuprite_files_present: bool


class DatasetSummary(BaseModel):
    id: str
    name: str
    kind: str
    sensor: str
    sensor_type: str
    platform: str
    rows: int
    cols: int
    bands: int
    valid_pixels: int
    georeferenced: bool | None = None
    created: str | None = None
    unmixing_allowed: bool | None = None
    parent_id: str | None = None


class AOIRequest(BaseModel):
    pixel_window: list[int] | None = Field(None, description="[row0, row1, col0, col1] (end exclusive)")
    bbox_lonlat: list[float] | None = Field(None, description="[min_lon, min_lat, max_lon, max_lat] WGS84")
    geojson: dict | None = Field(None, description="WGS84 GeoJSON geometry or Feature")
    name: str | None = None


class PixelSpectrum(BaseModel):
    row: int
    col: int
    mask_code: int
    mask_label: str
    lon: float | None = None
    lat: float | None = None
    wavelengths_um: list[float]
    reflectance: list[float | None]


class ResampleRequest(BaseModel):
    dataset_id: str
    minerals: list[str] | None = None


class TrainRequest(BaseModel):
    dataset_id: str
    name: str | None = None
    minerals: list[str] | None = None
    architecture: Literal["fc", "cnn1d"] = "fc"
    epochs_stage1: int = Field(60, ge=1, le=1000)
    epochs_stage2: int = Field(40, ge=0, le=1000)
    batch_size: int = Field(512, ge=16, le=16384)
    lr: float = Field(1e-3, gt=0, lt=1)
    lr_stage2: float = Field(2e-4, gt=0, lt=1)
    n_synthetic: int = Field(60000, ge=1000, le=1_000_000)
    dirichlet_alpha: float = Field(0.3, gt=0, le=10)
    max_active: int = Field(4, ge=1, le=50)
    snr_min: float = Field(20.0, ge=0, le=100)
    snr_max: float = Field(40.0, ge=0, le=100)
    brightness_min: float = Field(0.5, gt=0, le=2)
    brightness_max: float = Field(1.2, gt=0, le=2)
    bilinear_max: float = Field(0.1, ge=0, le=1)
    lambda_rec: float = Field(1.0, ge=0)
    lambda_sam: float = Field(0.1, ge=0)
    lambda_sparse: float = Field(0.001, ge=0)
    sparsity_type: Literal["entropy", "l_half"] = "entropy"
    lambda_tv: float = Field(0.0, ge=0)
    learnable_endmembers: bool = False
    lambda_drift: float = Field(10.0, ge=0)
    scale_head: bool = True
    lambda_synth: float = Field(1.0, ge=0)
    patience: int = Field(8, ge=1, le=200)
    val_fraction: float = Field(0.2, gt=0, lt=0.9)
    block_size: int = Field(16, ge=4, le=256)
    dropout: float = Field(0.1, ge=0, lt=0.9)
    seed: int = 42
    device: Literal["auto", "cpu", "cuda"] = "auto"


class PredictRequest(BaseModel):
    dataset_id: str
    model_id: str
    dominant_threshold: float = Field(0.3, ge=0, le=1)
    sam_threshold_deg: float = Field(10.0, gt=0, le=90)
    run_fcls: bool = True
    device: Literal["auto", "cpu", "cuda"] = "auto"


class IndicesRequest(BaseModel):
    dataset_id: str


class JobCreated(BaseModel):
    job_id: str


class JobStatus(BaseModel):
    job_id: str
    kind: str
    status: str
    progress: float
    message: str | None = None
    created: str
    finished: str | None = None
    result: Any = None
    error: str | None = None
    epoch: int | None = None
    total_epochs: int | None = None
    stage: int | None = None
    train_loss: float | None = None
    val_loss: float | None = None
    history: list[dict] = []
