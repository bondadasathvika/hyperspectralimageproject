"""PNG rendering of composites, bands, masks and abundance maps (all computed from stored arrays)."""
from __future__ import annotations

import io

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

# Single-hue sequential ramps (dark = low, receding into the dark UI surface; light = high).
for _name, _steps in {
    "hm_blue": ["#0b1730", "#104281", "#256abf", "#3987e5", "#86b6ef", "#cde2fb"],
    "hm_orange": ["#1a0f08", "#6b2a0c", "#a8410f", "#d95926", "#f09a6c", "#fbd9c4"],
}.items():
    if _name not in colormaps:
        colormaps.register(LinearSegmentedColormap.from_list(_name, _steps))

# Fixed qualitative colours for minerals (index-stable) and for mask classes.
# Order validated (adjacent CVD dE >= 8.4, normal-vision >= 15, contrast >= 3:1) on the dark surface #0f1a2b.
MINERAL_COLORS = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767",
                  "#1aa3bd", "#a8692e", "#b04fc0", "#7c9a1e", "#6b7a90", "#8a8f3a", "#5a6fb0", "#9a5a5a"]
UNCLASSIFIED_COLOR = "#3a3f4b"
MASKED_COLOR = (0, 0, 0, 0)
MASK_COLORS = {0: (0, 0, 0, 0), 1: (40, 40, 40, 255), 2: (255, 255, 255, 255), 3: (90, 90, 140, 255),
               4: (30, 110, 220, 255), 5: (40, 170, 60, 255), 6: (220, 40, 40, 255), 7: (120, 120, 120, 200),
               8: (255, 150, 0, 255)}


def hex_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def to_png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def nearest_band(wl, target_um) -> int:
    return int(np.argmin(np.abs(np.asarray(wl) - target_um)))


def stretch(arr: np.ndarray, valid: np.ndarray, lo=2, hi=98) -> np.ndarray:
    v = arr[valid & np.isfinite(arr)]
    if v.size == 0:
        return np.zeros_like(arr)
    a, b = np.percentile(v, [lo, hi])
    return np.clip((arr - a) / max(b - a, 1e-9), 0, 1)


def composite(cube, wl, targets_um, valid) -> tuple[bytes, list[int]]:
    idx = [nearest_band(wl, t) for t in targets_um]
    rgb = np.stack([stretch(np.asarray(cube[..., i], float), valid) for i in idx], axis=2)
    rgba = np.zeros(rgb.shape[:2] + (4,), np.uint8)
    rgba[..., :3] = (np.nan_to_num(rgb) * 255).astype(np.uint8)
    rgba[..., 3] = np.where(np.isfinite(np.asarray(cube[..., idx[0]])), 255, 0)
    return to_png(rgba), idx


def scalar_map(arr: np.ndarray, vmin: float, vmax: float, cmap: str = "viridis", alpha_mask=None) -> bytes:
    a = np.asarray(arr, float)
    norm = np.clip((a - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    rgba = (colormaps[cmap](np.nan_to_num(norm)) * 255).astype(np.uint8)
    hide = ~np.isfinite(a)
    if alpha_mask is not None:
        hide |= alpha_mask
    rgba[hide] = MASKED_COLOR
    return to_png(rgba)


def mask_map(mask: np.ndarray) -> bytes:
    rgba = np.zeros(mask.shape + (4,), np.uint8)
    for k, c in MASK_COLORS.items():
        rgba[mask == k] = c
    rgba[mask == 0] = (0, 0, 0, 0)
    return to_png(rgba)


def class_map(labels: np.ndarray, n_classes: int) -> bytes:
    """labels: -1 = masked, -2 = unclassified (below threshold), 0..K-1 = mineral."""
    rgba = np.zeros(labels.shape + (4,), np.uint8)
    for k in range(n_classes):
        rgba[labels == k] = (*hex_rgb(MINERAL_COLORS[k % len(MINERAL_COLORS)]), 255)
    rgba[labels == -2] = (*hex_rgb(UNCLASSIFIED_COLOR), 255)
    return to_png(rgba)


def rgb_abundance(a_r, a_g, a_b) -> bytes:
    rgb = np.stack([a_r, a_g, a_b], axis=2)
    hide = ~np.isfinite(rgb).all(axis=2)
    rgba = np.zeros(rgb.shape[:2] + (4,), np.uint8)
    rgba[..., :3] = (np.clip(np.nan_to_num(rgb), 0, 1) * 255).astype(np.uint8)
    rgba[..., 3] = np.where(hide, 0, 255)
    return to_png(rgba)
