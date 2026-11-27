"""NASA EMIT L2A surface reflectance reader (NetCDF4, EMIT_L2A_RFL_*.nc), with optional L2A mask file.

Product layout (EMIT L2A User Guide / Data Product User Guide):
  reflectance (downtrack, crosstrack, bands) float32, fill -9999
  sensor_band_parameters/wavelengths, fwhm (nm), good_wavelengths (1 good / 0 bad)
  location/glt_x, glt_y (ortho_y, ortho_x), 1-based, 0 = no data; lat, lon
  global attrs: geotransform (GDAL order), spatial_ref (WKT, EPSG:4326), time_coverage_start
Mask file EMIT_L2A_MASK_*.nc: mask (downtrack, crosstrack, mask_bands), names in sensor_band_parameters/mask_bands.
The swath is orthorectified with the GLT (nearest neighbour), so the output is on a regular EPSG:4326 grid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.io.geo import affine_from_gdal, bbox_to_window
from app.io.scene import RawScene

MAX_INGEST_GB = 3.0


def is_emit_l2a(path: Path) -> bool:
    try:
        import netCDF4
        with netCDF4.Dataset(path) as ds:
            return "reflectance" in ds.variables and "sensor_band_parameters" in ds.groups
    except Exception:
        return False


def is_emit_mask(path: Path) -> bool:
    try:
        import netCDF4
        with netCDF4.Dataset(path) as ds:
            return "mask" in ds.variables and "sensor_band_parameters" in ds.groups
    except Exception:
        return False


def _ortho(glt_x, glt_y, swath: np.ndarray, fill) -> np.ndarray:
    valid = (glt_x > 0) & (glt_y > 0)
    out_shape = glt_x.shape + swath.shape[2:]
    out = np.full(out_shape, fill, dtype=swath.dtype)
    out[valid] = swath[glt_y[valid] - 1, glt_x[valid] - 1]
    return out


def read_emit(path: Path, mask_path: Path | None = None, bbox_lonlat=None) -> RawScene:
    import netCDF4
    log: list[str] = []
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        sbp = ds.groups["sensor_band_parameters"]
        wl = np.asarray(sbp.variables["wavelengths"][:], dtype=np.float64) / 1000.0
        fwhm = np.asarray(sbp.variables["fwhm"][:], dtype=np.float64) / 1000.0
        good = np.asarray(sbp.variables["good_wavelengths"][:]).astype(bool) if "good_wavelengths" in sbp.variables \
            else np.ones(wl.size, bool)
        loc = ds.groups["location"]
        glt_x = np.asarray(loc.variables["glt_x"][:]).astype(np.int64)
        glt_y = np.asarray(loc.variables["glt_y"][:]).astype(np.int64)
        gt = [float(v) for v in ds.getncattr("geotransform")]
        crs_wkt = ds.getncattr("spatial_ref")
        date = ds.getncattr("time_coverage_start") if "time_coverage_start" in ds.ncattrs() else None
        transform = affine_from_gdal(gt)
        rows, cols = glt_x.shape
        log.append(f"EMIT L2A: swath {ds.variables['reflectance'].shape}, ortho grid {rows}x{cols}, {wl.size} bands "
                   f"{wl.min():.3f}-{wl.max():.3f} um; {int((~good).sum())} bands flagged bad by provider.")
        r0, r1, c0, c1 = 0, rows, 0, cols
        if bbox_lonlat is not None:
            r0, r1, c0, c1 = bbox_to_window(crs_wkt, tuple(transform)[:6], rows, cols, bbox_lonlat)
            log.append(f"AOI crop on ortho grid: rows {r0}:{r1}, cols {c0}:{c1}.")
        gx, gy = glt_x[r0:r1, c0:c1], glt_y[r0:r1, c0:c1]
        gb = float(gx.size * wl.size * 4) / 1e9
        if gb > MAX_INGEST_GB:
            raise ValueError(f"Selected area needs {gb:.1f} GB in memory (> {MAX_INGEST_GB} GB). "
                             "Provide an AOI bounding box at upload to crop the scene.")
        valid = (gx > 0) & (gy > 0)
        if not valid.any():
            raise ValueError("AOI contains no EMIT pixels.")
        ys, xs = gy[valid] - 1, gx[valid] - 1
        ymin, ymax, xmin, xmax = ys.min(), ys.max(), xs.min(), xs.max()
        slab = np.asarray(ds.variables["reflectance"][ymin:ymax + 1, xmin:xmax + 1, :], dtype=np.float32)
        cube = np.full(gx.shape + (wl.size,), np.nan, np.float32)
        cube[valid] = slab[ys - ymin, xs - xmin]
        fill = cube <= -9990
        cube[fill] = np.nan
        nodata = ~valid | np.all(~np.isfinite(cube), axis=2)
        new_t = transform @ transform.translation(c0, r0)
    log.append("Reflectance is unitless surface reflectance (no scale factor in EMIT L2A); fill -9999 set to NaN.")

    qm: dict[str, np.ndarray] = {}
    if mask_path is not None:
        with netCDF4.Dataset(mask_path) as mds:
            mds.set_auto_mask(False)
            names = [str(n) for n in mds.groups["sensor_band_parameters"].variables["mask_bands"][:]]
            m = np.asarray(mds.variables["mask"][:])
            o = _ortho(gx, gy, m[..., :], 0)
            for i, n in enumerate(names):
                ln = n.lower()
                if "dilated cloud" in ln:
                    qm["cloud"] = qm.get("cloud", np.zeros(gx.shape, bool)) | (o[..., i] > 0)
                elif ln.startswith("cloud") or "cirrus" in ln:
                    qm["cloud"] = qm.get("cloud", np.zeros(gx.shape, bool)) | (o[..., i] > 0)
                elif "water" in ln:
                    qm["water"] = o[..., i] > 0
            log.append(f"EMIT L2A mask applied: bands {names}. Cloud = cloud|cirrus|dilated cloud; water flag used.")
    else:
        log.append("No EMIT L2A MASK file supplied: provider cloud mask unavailable; only NDVI/NDWI masks applied.")

    return RawScene(cube=cube, wavelengths_um=wl, fwhm_um=fwhm, sensor="EMIT", sensor_type="hyperspectral",
                    platform="satellite", crs_wkt=crs_wkt, transform=tuple(new_t)[:6], nodata=nodata,
                    quality_masks=qm, provider_bad_bands=~good, acquisition_date=date, log=log)
