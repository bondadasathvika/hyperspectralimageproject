"""Reproject display images to WGS84 so they can be overlaid on a Leaflet basemap."""
from __future__ import annotations

import numpy as np


def rgba_to_wgs84(rgba: np.ndarray, crs_wkt: str, transform):
    """Nearest-neighbour reprojection of an RGBA image to EPSG:4326. Returns (rgba, [[s, w], [n, e]])."""
    from rasterio.crs import CRS
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    from app.io.geo import affine_from_tuple
    src_crs = CRS.from_wkt(crs_wkt)
    h, w = rgba.shape[:2]
    A = affine_from_tuple(transform)
    dst = CRS.from_epsg(4326)
    if src_crs.is_geographic and abs(A.b) < 1e-12 and abs(A.d) < 1e-12:
        west, north = A.c, A.f
        east, south = west + A.a * w, north + A.e * h
        return rgba, [[min(south, north), min(west, east)], [max(south, north), max(west, east)]]
    left, top = A @ (0, 0)
    right, bottom = A @ (w, h)
    t, dw, dh = calculate_default_transform(src_crs, dst, w, h, left=min(left, right), bottom=min(top, bottom),
                                            right=max(left, right), top=max(top, bottom))
    out = np.zeros((4, dh, dw), np.uint8)
    for i in range(4):
        reproject(rgba[..., i], out[i], src_transform=A, src_crs=src_crs, dst_transform=t, dst_crs=dst,
                  resampling=Resampling.nearest)
    west, north = t.c, t.f
    east, south = west + t.a * dw, north + t.e * dh
    return np.moveaxis(out, 0, -1), [[south, west], [north, east]]
