"""Readers built on rasterio: generic GeoTIFF, ENVI, EnMAP L2A, Sentinel-2 L2A, Landsat 8/9 C2 L2, ASTER stacks."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from app.io.geo import bbox_to_window
from app.io.scene import RawScene
from app.io.sensors import ASTER, ASTER_SWIR_FAILURE, LANDSAT_OLI, SENTINEL2


def _window(src, bbox_lonlat):
    if bbox_lonlat is None:
        return None, 0, 0
    r0, r1, c0, c1 = bbox_to_window(src.crs.to_wkt() if src.crs else None, tuple(src.transform)[:6],
                                    src.height, src.width, bbox_lonlat)
    return Window(c0, r0, c1 - c0, r1 - r0), r0, c0


def _georef(src, window):
    t = src.window_transform(window) if window is not None else src.transform
    return (src.crs.to_wkt() if src.crs else None), tuple(t)[:6]


def _parse_envi_list(s: str) -> list[float]:
    return [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]


def _read_hdr(hdr: Path) -> dict:
    from spectral.io.envi import read_envi_header
    return read_envi_header(str(hdr))


def _wl_to_um(wl: np.ndarray, units: str | None) -> np.ndarray:
    u = (units or "").lower()
    if u.startswith("nan") or u.startswith("nm") or (not u and np.nanmedian(wl) > 100):
        return wl / 1000.0
    return wl


def _finish(cube: np.ndarray, nodata_val, log: list[str], scale: float | None = None, offset: float = 0.0):
    cube = cube.astype(np.float32)
    nod = np.zeros(cube.shape[:2], bool)
    if nodata_val is not None and np.isfinite(nodata_val):
        nod |= np.all(cube == nodata_val, axis=2)
    if scale is None:
        p99 = np.nanpercentile(cube[~nod], 99) if (~nod).any() else 0
        if p99 > 100:
            scale = 1e-4
            log.append(f"99th percentile = {p99:.0f} > 100: assumed reflectance x 10,000, scale 1e-4 applied.")
        else:
            scale = 1.0
    if scale != 1.0 or offset:
        cube = cube * scale + offset
        log.append(f"Applied scale {scale} and offset {offset}.")
    cube[nod] = np.nan
    return cube, nod


# --------------------------------------------------------------------------- generic GeoTIFF / ENVI
def read_envi(hdr: Path, bbox_lonlat=None, sensor: str | None = None) -> RawScene:
    h = _read_hdr(hdr)
    data = None
    for ext in ("", ".img", ".dat", ".bsq", ".bil", ".bip", ".raw"):
        cand = hdr.with_suffix(ext) if ext else hdr.with_suffix("")
        if cand.exists() and cand != hdr:
            data = cand; break
    if data is None:
        raise FileNotFoundError(f"ENVI data file for {hdr.name} not found (expected same name without .hdr).")
    log = [f"ENVI file {data.name} ({h.get('interleave', '?')} interleave)."]
    if "wavelength" not in h:
        raise ValueError("ENVI header has no 'wavelength' field; band wavelengths are required.")
    wl = _wl_to_um(np.asarray(h["wavelength"], dtype=np.float64), h.get("wavelength units"))
    fw = _wl_to_um(np.asarray(h["fwhm"], dtype=np.float64), h.get("wavelength units")) if "fwhm" in h else None
    bbl = (np.asarray(h["bbl"], dtype=float) == 0) if "bbl" in h else None
    scale = 1.0 / float(h["reflectance scale factor"]) if "reflectance scale factor" in h else None
    with rasterio.open(data) as src:
        win, _, _ = _window(src, bbox_lonlat)
        arr = np.moveaxis(src.read(window=win), 0, -1)
        crs, t = _georef(src, win)
        nod_val = float(h["data ignore value"]) if "data ignore value" in h else src.nodata
    if scale is not None:
        log.append(f"ENVI 'reflectance scale factor' = {1 / scale:g}.")
    cube, nod = _finish(arr, nod_val, log, scale)
    return RawScene(cube=cube, wavelengths_um=wl, fwhm_um=fw, sensor=sensor or "generic-hyperspectral",
                    sensor_type="hyperspectral", platform="satellite" if sensor in ("hyperion", "enmap", "prisma") else "unknown",
                    crs_wkt=crs, transform=t, nodata=nod, provider_bad_bands=bbl, log=log)


def read_geotiff(path: Path, bbox_lonlat=None, sensor: str | None = None, acquisition_date: str | None = None) -> RawScene:
    log = [f"GeoTIFF {path.name}."]
    with rasterio.open(path) as src:
        win, _, _ = _window(src, bbox_lonlat)
        arr = np.moveaxis(src.read(window=win), 0, -1)
        crs, t = _georef(src, win)
        nod_val = src.nodata
        descs = list(src.descriptions)
        envi = src.tags(ns="ENVI")
        wl = fw = None
        if "wavelength" in envi:
            wl = _wl_to_um(np.asarray(_parse_envi_list(envi["wavelength"])), envi.get("wavelength_units"))
            if "fwhm" in envi:
                fw = _wl_to_um(np.asarray(_parse_envi_list(envi["fwhm"])), envi.get("wavelength_units"))
            log.append("Wavelengths read from ENVI metadata domain.")
        else:
            tags = [src.tags(i + 1) for i in range(src.count)]
            if all("wavelength" in tg for tg in tags):
                wl = _wl_to_um(np.array([float(tg["wavelength"]) for tg in tags]), tags[0].get("wavelength_units"))
                if all("fwhm" in tg for tg in tags):
                    fw = _wl_to_um(np.array([float(tg["fwhm"]) for tg in tags]), tags[0].get("wavelength_units"))
                log.append("Wavelengths read from per-band tags.")
    hdr = path.with_suffix(".hdr")
    if wl is None and hdr.exists():
        h = _read_hdr(hdr)
        wl = _wl_to_um(np.asarray(h["wavelength"], dtype=float), h.get("wavelength units"))
        fw = _wl_to_um(np.asarray(h["fwhm"], dtype=float), h.get("wavelength units")) if "fwhm" in h else None
        log.append("Wavelengths read from sidecar .hdr.")
    band_names = None
    stype = "hyperspectral"
    s = (sensor or "").lower()
    table = {"sentinel-2": SENTINEL2, "landsat-8/9": LANDSAT_OLI, "aster": ASTER}.get(s)
    if table is not None:
        stype = "multispectral"
        names = [d for d in descs if d]
        if len(names) == arr.shape[2] and all(n.upper() in table for n in names):
            band_names = [n.upper() for n in names]
        else:
            default = {"sentinel-2": ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"],
                       "landsat-8/9": ["B1", "B2", "B3", "B4", "B5", "B6", "B7"],
                       "aster": list(ASTER.keys())}[s]
            if arr.shape[2] != len(default):
                raise ValueError(f"{sensor} stack has {arr.shape[2]} bands; expected band descriptions or order {default}.")
            band_names = default
            log.append(f"No band descriptions: assumed documented band order {default}.")
        wl = np.array([table[b][0] for b in band_names]); fw = np.array([table[b][1] for b in band_names])
    if wl is None:
        raise ValueError("No band wavelengths found (ENVI tags, per-band 'wavelength' tags or sidecar .hdr). "
                         "For multispectral stacks choose the sensor (sentinel-2, landsat-8/9, aster).")
    cube, nod = _finish(arr, nod_val, log)
    bad = np.zeros(wl.size, bool)
    if s == "aster":
        if not acquisition_date:
            raise ValueError("ASTER requires the acquisition date (SWIR detector failed in April 2008).")
        if acquisition_date >= ASTER_SWIR_FAILURE:
            bad = wl > 1.0
            log.append(f"ASTER acquired {acquisition_date} (after {ASTER_SWIR_FAILURE}): SWIR bands 4-9 flagged invalid.")
    return RawScene(cube=cube, wavelengths_um=wl, fwhm_um=fw, sensor=sensor or "generic-hyperspectral",
                    sensor_type=stype, platform="satellite" if table is not None else "unknown", band_names=band_names,
                    crs_wkt=crs, transform=t, nodata=nod, provider_bad_bands=bad, acquisition_date=acquisition_date,
                    log=log)


# --------------------------------------------------------------------------- EnMAP L2A
def find_enmap(folder: Path):
    img = next((p for p in folder.rglob("*SPECTRAL_IMAGE*.TIF") if "QL_" not in p.name), None) or \
        next((p for p in folder.rglob("*SPECTRAL_IMAGE*.tif")), None)
    xml = next((p for p in folder.rglob("*METADATA.XML")), None)
    return (img, xml) if img and xml else None


def read_enmap(folder: Path, bbox_lonlat=None) -> RawScene:
    """EnMAP L2A: SPECTRAL_IMAGE GeoTIFF + METADATA.XML (bandCharacterisation: wavelengthCenterOfBand, FWHMOfBand,
    GainOfBand, OffsetOfBand). Quality layers QL_QUALITY_CLOUD / CLOUDSHADOW / QL_PIXELMASK if present.
    NOTE: implemented from the EnMAP product specification; not yet validated against a real EnMAP file here."""
    img, xml = find_enmap(folder)
    root = ET.parse(xml).getroot()
    wl, fw, gain, off = [], [], [], []
    for b in root.iter("bandID"):
        wl.append(float(b.findtext("wavelengthCenterOfBand")))
        fw.append(float(b.findtext("FWHMOfBand")))
        gain.append(float(b.findtext("GainOfBand") or "nan")); off.append(float(b.findtext("OffsetOfBand") or "nan"))
    wl, fw = np.asarray(wl) / 1000.0, np.asarray(fw) / 1000.0
    gain, off = np.asarray(gain), np.asarray(off)
    log = [f"EnMAP L2A {img.name}: {wl.size} bands from METADATA.XML."]
    with rasterio.open(img) as src:
        win, _, _ = _window(src, bbox_lonlat)
        arr = np.moveaxis(src.read(window=win), 0, -1).astype(np.float32)
        crs, t = _georef(src, win)
        nod_val = src.nodata if src.nodata is not None else -32768
    nod = np.all(arr == nod_val, axis=2)
    if np.all(np.isfinite(gain)) and np.all((gain > 0) & (gain < 0.01)):
        arr = arr * gain[None, None, :] + np.nan_to_num(off)[None, None, :]
        log.append("Applied per-band GainOfBand / OffsetOfBand from metadata.")
    else:
        arr = arr / 10000.0
        log.append("Metadata gains not usable as reflectance scale: applied documented L2A scale 1/10,000.")
    arr[nod] = np.nan
    qm = {}
    for key, pat in (("cloud", "QL_QUALITY_CLOUD.TIF"), ("shadow", "QL_QUALITY_CLOUDSHADOW.TIF")):
        p = next((q for q in folder.rglob(f"*{pat}")), None)
        if p:
            with rasterio.open(p) as src:
                qm[key] = src.read(1, window=_window(src, bbox_lonlat)[0]) > 0
            log.append(f"EnMAP {pat} applied.")
    return RawScene(cube=arr, wavelengths_um=wl, fwhm_um=fw, sensor="EnMAP", sensor_type="hyperspectral",
                    platform="satellite", crs_wkt=crs, transform=t, nodata=nod, quality_masks=qm, log=log)


# --------------------------------------------------------------------------- Sentinel-2 L2A
def find_sentinel2(folder: Path):
    return next((p for p in folder.rglob("MTD_MSIL2A.xml")), None)


def read_sentinel2(folder: Path, bbox_lonlat=None) -> RawScene:
    """Sentinel-2 L2A SAFE: uses the 20 m bands (B02..B07, B8A, B11, B12) and SCL.
    Reflectance = (DN + BOA_ADD_OFFSET) / BOA_QUANTIFICATION_VALUE (offset -1000 since baseline 04.00)."""
    mtd = find_sentinel2(folder)
    root = ET.parse(mtd).getroot()
    q = float(next((e.text for e in root.iter() if e.tag.endswith("BOA_QUANTIFICATION_VALUE")), "10000"))
    offs = {}
    for e in root.iter():
        if e.tag.endswith("BOA_ADD_OFFSET"):
            offs[int(e.get("band_id"))] = float(e.text)
    date = next((e.text for e in root.iter() if e.tag.endswith("PRODUCT_START_TIME")), None)
    names = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
    band_idx = {"B01": 0, "B02": 1, "B03": 2, "B04": 3, "B05": 4, "B06": 5, "B07": 6, "B08": 7, "B8A": 8,
                "B09": 9, "B10": 10, "B11": 11, "B12": 12}
    log = [f"Sentinel-2 L2A {mtd.parent.name}; quantification {q}, offsets {sorted(set(offs.values())) or [0]}."]
    layers, crs, t = [], None, None
    for n in names + ["SCL"]:
        p = next(folder.rglob(f"*R20m/*_{n}_20m.jp2"), None)
        if p is None:
            raise FileNotFoundError(f"Sentinel-2 band {n} (20 m) not found in SAFE.")
        with rasterio.open(p) as src:
            win, _, _ = _window(src, bbox_lonlat)
            a = src.read(1, window=win)
            if crs is None:
                crs, t = _georef(src, win)
        layers.append(a)
    dn = np.stack(layers[:-1], axis=2).astype(np.float32)
    scl = layers[-1]
    nod = (scl == 0) | np.all(dn == 0, axis=2)
    off = np.array([offs.get(band_idx[n], 0.0) for n in names], np.float32)
    cube = (dn + off) / q
    cube[nod] = np.nan
    qm = {"cloud": np.isin(scl, [8, 9, 10]), "shadow": scl == 3, "water": scl == 6, "saturated": scl == 1}
    log.append("SCL classes used: 8/9 cloud, 10 cirrus, 3 cloud shadow, 6 water, 1 saturated, 0 no data.")
    wl = np.array([SENTINEL2[n][0] for n in names]); fw = np.array([SENTINEL2[n][1] for n in names])
    return RawScene(cube=cube, wavelengths_um=wl, fwhm_um=fw, sensor="Sentinel-2", sensor_type="multispectral",
                    platform="satellite", band_names=names, crs_wkt=crs, transform=t, nodata=nod, quality_masks=qm,
                    acquisition_date=date, log=log)


# --------------------------------------------------------------------------- Landsat 8/9 Collection 2 L2
def find_landsat(folder: Path):
    return next((p for p in folder.rglob("*_SR_B4.TIF")), None)


def read_landsat(folder: Path, bbox_lonlat=None) -> RawScene:
    """Landsat 8/9 C2 L2: SR = DN * 2.75e-5 - 0.2. QA_PIXEL bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud,
    4 cloud shadow, 7 water."""
    b4 = find_landsat(folder)
    stem = b4.name[: -len("_SR_B4.TIF")]
    names = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]
    layers, crs, t = [], None, None
    for n in names:
        with rasterio.open(b4.parent / f"{stem}_SR_{n}.TIF") as src:
            win, _, _ = _window(src, bbox_lonlat)
            layers.append(src.read(1, window=win))
            if crs is None:
                crs, t = _georef(src, win)
    with rasterio.open(b4.parent / f"{stem}_QA_PIXEL.TIF") as src:
        qa = src.read(1, window=_window(src, bbox_lonlat)[0]).astype(np.uint16)
    dn = np.stack(layers, axis=2).astype(np.float32)
    nod = ((qa & 1) > 0) | np.all(dn == 0, axis=2)
    cube = dn * 2.75e-5 - 0.2
    cube[nod] = np.nan
    bit = lambda b: (qa >> b) & 1 > 0  # noqa: E731
    qm = {"cloud": bit(1) | bit(2) | bit(3), "shadow": bit(4), "water": bit(7)}
    log = [f"Landsat C2 L2 {stem}: SR = DN*2.75e-5 - 0.2; QA_PIXEL cloud/cirrus/dilated/shadow/water bits applied."]
    m = re.search(r"_(\d{8})_", stem)
    date = f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}" if m else None
    wl = np.array([LANDSAT_OLI[n][0] for n in names]); fw = np.array([LANDSAT_OLI[n][1] for n in names])
    return RawScene(cube=cube, wavelengths_um=wl, fwhm_um=fw, sensor="Landsat-8/9", sensor_type="multispectral",
                    platform="satellite", band_names=names, crs_wkt=crs, transform=t, nodata=nod, quality_masks=qm,
                    acquisition_date=date, log=log)
