"""Detect the product type of uploaded files and dispatch to the right reader."""
from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path

from app.io import emit_reader, hdf_readers, raster_readers
from app.io.mat_reader import load_generic_mat
from app.io.scene import RawScene


def extract_archives(folder: Path) -> None:
    for p in list(folder.iterdir()):
        name = p.name.lower()
        if name.endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                _safe_extract_zip(z, folder)
        elif name.endswith((".tar", ".tar.gz", ".tgz")):
            with tarfile.open(p) as t:
                t.extractall(folder, filter="data")


def _safe_extract_zip(z: zipfile.ZipFile, dest: Path):
    dest = dest.resolve()
    for m in z.infolist():
        target = (dest / m.filename).resolve()
        if not str(target).startswith(str(dest)):
            raise ValueError(f"Unsafe path in archive: {m.filename}")
    z.extractall(dest)


def read_any(folder: Path, sensor_hint: str | None = None, bbox_lonlat=None,
             acquisition_date: str | None = None) -> RawScene:
    extract_archives(folder)
    files = [p for p in folder.rglob("*") if p.is_file()]
    low = {p: p.name.lower() for p in files}
    hint = (sensor_hint or "").lower() or None

    ncs = [p for p in files if low[p].endswith(".nc")]
    if ncs:
        rfl = next((p for p in ncs if emit_reader.is_emit_l2a(p)), None)
        if rfl:
            mask = next((p for p in ncs if p != rfl and emit_reader.is_emit_mask(p)), None)
            return emit_reader.read_emit(rfl, mask, bbox_lonlat)
    for p in files:
        if low[p].endswith((".he5", ".h5", ".hdf5")) and hdf_readers.is_prisma(p):
            return hdf_readers.read_prisma(p, bbox_lonlat)
    if raster_readers.find_enmap(folder):
        return raster_readers.read_enmap(folder, bbox_lonlat)
    if raster_readers.find_sentinel2(folder):
        return raster_readers.read_sentinel2(folder, bbox_lonlat)
    if raster_readers.find_landsat(folder):
        return raster_readers.read_landsat(folder, bbox_lonlat)
    mats = [p for p in files if low[p].endswith(".mat")]
    if mats:
        return load_generic_mat(mats[0])
    hdrs = [p for p in files if low[p].endswith(".hdr")]
    tifs = [p for p in files if low[p].endswith((".tif", ".tiff"))]
    if tifs:
        return raster_readers.read_geotiff(tifs[0], bbox_lonlat, hint, acquisition_date)
    if hdrs:
        return raster_readers.read_envi(hdrs[0], bbox_lonlat, hint)
    if ncs:
        raise ValueError("NetCDF file is not an EMIT L2A reflectance product (missing 'reflectance' / "
                         "'sensor_band_parameters'). EMIT L1B radiance is not supported: use L2A reflectance.")
    raise ValueError("Unrecognised file type. Supported: MAT, GeoTIFF, ENVI (.hdr + data), EMIT L2A NetCDF, "
                     "PRISMA L2D HE5, EnMAP L2A folder/zip, Sentinel-2 L2A SAFE zip, Landsat C2 L2 zip/tar.")
