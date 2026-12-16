"""Training targets: Gaussian keypoint heatmaps and limb orientation fields.

Coordinates passed in are INPUT-image pixels; they are converted to heatmap cells
with the same convention as ``sipose.decode`` (cell centre = (i + 0.5) * s - 0.5).
"""

from __future__ import annotations

import numpy as np


def input_to_heatmap(xy: np.ndarray, stride: float) -> np.ndarray:
    return (np.asarray(xy, dtype=np.float64) + 0.5) / stride - 0.5


def gaussian_heatmaps(xy_hm: np.ndarray, valid: np.ndarray, hw: tuple[int, int], sigma: float = 2.0) -> np.ndarray:
    """xy_hm: (K, 2) heatmap-cell coords. Missing keypoints -> all-zero map."""
    h, w = hw
    k = xy_hm.shape[0]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((k, h, w), dtype=np.float32)
    for j in range(k):
        if not valid[j]:
            continue
        x, y = xy_hm[j]
        out[j] = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2.0 * sigma**2))
    return out


def limb_fields(xy_hm: np.ndarray, valid: np.ndarray, limbs, hw: tuple[int, int], width: float = 1.5):
    """Part-affinity-style unit-vector field per limb.

    Returns (field (2L, H, W), mask (L, H, W)). A pixel gets the unit vector a->b if
    its distance to the segment is <= ``width`` cells; elsewhere the field is 0.
    The mask is 1 for limbs whose two endpoints are annotated (supervise the whole
    map, including the zeros), else 0 (skip the limb entirely).
    """
    h, w = hw
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    nl = len(limbs)
    field = np.zeros((2 * nl, h, w), dtype=np.float32)
    mask = np.zeros((nl, h, w), dtype=np.float32)
    for li, (a, b) in enumerate(limbs):
        if not (valid[a] and valid[b]):
            continue
        mask[li] = 1.0
        pa, pb = xy_hm[a].astype(np.float32), xy_hm[b].astype(np.float32)
        d = pb - pa
        n = float(np.hypot(d[0], d[1]))
        if n < 1e-3:
            continue
        u = d / n
        rx, ry = xs - pa[0], ys - pa[1]
        along = rx * u[0] + ry * u[1]
        perp = np.abs(rx * u[1] - ry * u[0])
        on = (along >= -width) & (along <= n + width) & (perp <= width)
        field[2 * li][on] = u[0]
        field[2 * li + 1][on] = u[1]
    return field, mask
