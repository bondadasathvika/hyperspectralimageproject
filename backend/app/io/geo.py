"""Georeferencing helpers (CRS, affine transforms, AOI windows)."""
from __future__ import annotations

import numpy as np
from affine import Affine
from pyproj import CRS, Transformer


def affine_from_tuple(t) -> Affine | None:
    return None if t is None else Affine(*t[:6])


def affine_from_gdal(gt) -> Affine:
    """GDAL geotransform (c, a, b, f, d, e) -> Affine(a, b, c, d, e, f)."""
    return Affine.from_gdal(*[float(x) for x in gt])


def wgs84_bounds(crs_wkt: str | None, transform, rows: int, cols: int):
    """Return [[south, west], [north, east]] in WGS84, or None if not georeferenced."""
    if not crs_wkt or transform is None:
        return None
    A = affine_from_tuple(transform)
    xs, ys = [], []
    for r, c in ((0, 0), (0, cols), (rows, 0), (rows, cols)):
        x, y = A @ (c, r)
        xs.append(x); ys.append(y)
    tr = Transformer.from_crs(CRS.from_user_input(crs_wkt), CRS.from_epsg(4326), always_xy=True)
    lon, lat = tr.transform(xs, ys)
    return [[float(min(lat)), float(min(lon))], [float(max(lat)), float(max(lon))]]


def pixel_to_lonlat(crs_wkt, transform, row: float, col: float):
    if not crs_wkt or transform is None:
        return None
    x, y = affine_from_tuple(transform) @ (col + 0.5, row + 0.5)
    tr = Transformer.from_crs(CRS.from_user_input(crs_wkt), CRS.from_epsg(4326), always_xy=True)
    lon, lat = tr.transform(x, y)
    return float(lon), float(lat)


def bbox_to_window(crs_wkt, transform, rows: int, cols: int, bbox_lonlat):
    """bbox_lonlat = (min_lon, min_lat, max_lon, max_lat) -> (row0, row1, col0, col1) clipped to the image."""
    if not crs_wkt or transform is None:
        raise ValueError("Scene is not georeferenced; use a pixel-coordinate AOI instead.")
    min_lon, min_lat, max_lon, max_lat = bbox_lonlat
    tr = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_user_input(crs_wkt), always_xy=True)
    lons = np.linspace(min_lon, max_lon, 21)
    lats = np.linspace(min_lat, max_lat, 21)
    edge_lon = np.concatenate([lons, lons, np.full(21, min_lon), np.full(21, max_lon)])
    edge_lat = np.concatenate([np.full(21, min_lat), np.full(21, max_lat), lats, lats])
    x, y = tr.transform(edge_lon, edge_lat)
    inv = ~affine_from_tuple(transform)
    c, r = inv @ (np.asarray(x), np.asarray(y))
    r0, r1 = int(np.floor(np.min(r))), int(np.ceil(np.max(r)))
    c0, c1 = int(np.floor(np.min(c))), int(np.ceil(np.max(c)))
    r0, c0 = max(r0, 0), max(c0, 0)
    r1, c1 = min(r1, rows), min(c1, cols)
    if r1 <= r0 or c1 <= c0:
        raise ValueError("AOI does not overlap the scene.")
    return r0, r1, c0, c1


def window_transform(transform, row0: int, col0: int):
    A = affine_from_tuple(transform)
    return tuple(A @ Affine.translation(col0, row0))[:6]


def polygon_mask(crs_wkt, transform, rows, cols, geojson_geom) -> np.ndarray:
    """Rasterise a WGS84 GeoJSON geometry onto the scene grid. Returns bool (rows, cols), True = inside."""
    from rasterio.features import rasterize
    from shapely.geometry import shape, mapping
    from shapely.ops import transform as shp_transform
    tr = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_user_input(crs_wkt), always_xy=True)
    geom = shp_transform(tr.transform, shape(geojson_geom))
    return rasterize([(mapping(geom), 1)], out_shape=(rows, cols), transform=affine_from_tuple(transform),
                     fill=0, dtype="uint8").astype(bool)
