"""PRISMA L2D (HDF5 / HE5) reader.

Layout (ASI PRISMA Product Specification, L2D):
  HDFEOS/SWATHS/PRS_L2D_HCO/Data Fields/VNIR_Cube, SWIR_Cube : uint16 (rows, bands, cols)
  global attrs: List_Cw_Vnir, List_Fwhm_Vnir, List_Cw_Swir, List_Fwhm_Swir (nm),
                List_Cw_Vnir_Flags / List_Cw_Swir_Flags (1 = valid band),
                L2ScaleVnirMin/Max, L2ScaleSwirMin/Max  -> reflectance = Min + DN * (Max - Min) / 65535
                Epsg_Code, Product_ULcorner_easting, Product_ULcorner_northing (L2D is geocoded, 30 m UTM)
NOTE: implemented from the specification; not yet validated against a real PRISMA file in this project.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.io.geo import bbox_to_window
from app.io.scene import RawScene


def is_prisma(path: Path) -> bool:
    try:
        import h5py
        with h5py.File(path, "r") as f:
            return "HDFEOS/SWATHS/PRS_L2D_HCO" in f or "HDFEOS/SWATHS/PRS_L2C_HCO" in f
    except Exception:
        return False


def _attr(f, name, default=None):
    v = f.attrs.get(name, default)
    if isinstance(v, bytes):
        v = v.decode()
    return v


def read_prisma(path: Path, bbox_lonlat=None) -> RawScene:
    import h5py
    from pyproj import CRS
    log: list[str] = []
    with h5py.File(path, "r") as f:
        level = "L2D" if "HDFEOS/SWATHS/PRS_L2D_HCO" in f else "L2C"
        base = f"HDFEOS/SWATHS/PRS_{level}_HCO/Data Fields"
        parts = []
        for arm in ("Vnir", "Swir"):
            cw = np.asarray(_attr(f, f"List_Cw_{arm}"), dtype=np.float64)
            fw = np.asarray(_attr(f, f"List_Fwhm_{arm}"), dtype=np.float64)
            flags = np.asarray(_attr(f, f"List_Cw_{arm}_Flags", np.ones_like(cw))).astype(bool)
            smin, smax = float(_attr(f, f"L2Scale{arm}Min")), float(_attr(f, f"L2Scale{arm}Max"))
            parts.append((arm, f[f"{base}/{arm.upper()}_Cube"], cw, fw, flags, smin, smax))
        rows, _, cols = parts[0][1].shape
        crs_wkt, transform = None, None
        if level == "L2D":
            epsg = int(_attr(f, "Epsg_Code"))
            ulx, uly = float(_attr(f, "Product_ULcorner_easting")), float(_attr(f, "Product_ULcorner_northing"))
            crs_wkt = CRS.from_epsg(epsg).to_wkt()
            transform = (30.0, 0.0, ulx, 0.0, -30.0, uly)
        r0, r1, c0, c1 = 0, rows, 0, cols
        if bbox_lonlat is not None:
            r0, r1, c0, c1 = bbox_to_window(crs_wkt, transform, rows, cols, bbox_lonlat)
            transform = (30.0, 0.0, transform[2] + 30.0 * c0, 0.0, -30.0, transform[5] - 30.0 * r0)
        cubes, wls, fws, bad = [], [], [], []
        for arm, dset, cw, fw, flags, smin, smax in parts:
            dn = np.asarray(dset[r0:r1, :, c0:c1], dtype=np.float32)          # (rows, bands, cols)
            refl = smin + dn * (smax - smin) / 65535.0
            cubes.append(np.moveaxis(refl, 1, 2)); wls.append(cw / 1000); fws.append(fw / 1000)
            bad.append(~flags | (cw <= 0))
            log.append(f"PRISMA {arm}: {cw.size} bands, reflectance = {smin} + DN*({smax}-{smin})/65535.")
        cube = np.concatenate(cubes, axis=2)
        wl = np.concatenate(wls); fw = np.concatenate(fws); bad = np.concatenate(bad)
        # Remove the VNIR/SWIR overlap: keep VNIR below the first valid SWIR band.
        nv = wls[0].size
        swir_min = np.min(wls[1][~bad[nv:]]) if (~bad[nv:]).any() else np.inf
        overlap = np.zeros_like(bad); overlap[:nv] = wls[0] >= swir_min
        bad |= overlap
        log.append(f"Flagged {int(overlap.sum())} VNIR bands overlapping SWIR (>= {swir_min:.3f} um).")
        order = np.argsort(wl)
        cube, wl, fw, bad = cube[:, :, order], wl[order], fw[order], bad[order]
        nodata = np.all(cube <= 0, axis=2)
        cube[nodata] = np.nan
        qm = {}
        for name in ("Cloud_Mask", "LandCover_Mask"):
            p = f"{base}/{name}"
            if p in f:
                m = np.asarray(f[p][r0:r1, c0:c1])
                if name == "Cloud_Mask":
                    qm["cloud"] = (m == 1)
                log.append(f"PRISMA {name} found and used.")
        if not qm:
            log.append("No PRISMA cloud mask in this product; only NDVI/NDWI masks applied.")
        log.append("PRISMA reader implemented from the product specification; validate against your file.")
        date = _attr(f, "Product_StartTime")
    return RawScene(cube=cube.astype(np.float32), wavelengths_um=wl, fwhm_um=fw, sensor="PRISMA",
                    sensor_type="hyperspectral", platform="satellite", crs_wkt=crs_wkt, transform=transform,
                    nodata=nodata, quality_masks=qm, provider_bad_bands=bad, acquisition_date=date, log=log)
