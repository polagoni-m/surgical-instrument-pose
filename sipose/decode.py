"""Heatmap decoding and coordinate transforms.

Conventions (mirrored exactly in cpp/src/decode.cpp):
  * Pixel centres sit at integer coordinates (OpenCV / "half-pixel" convention).
  * Heatmap cell i covers input pixels [i*s, (i+1)*s) with s = stride, so its centre
    maps to input coordinate (i + 0.5) * s - 0.5.
  * Input pixel u maps to original frame coordinate (u + 0.5) * (W0 / Win) - 0.5.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6


def argmax_2d(hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """hm: (..., H, W) -> integer (x, y) of the max and the max value (first max wins)."""
    h, w = hm.shape[-2:]
    flat = hm.reshape(*hm.shape[:-2], h * w)
    idx = flat.argmax(-1)
    return np.stack([idx % w, idx // w], -1).astype(np.float64), flat.max(-1)


def subpixel_offset(hm: np.ndarray, x: int, y: int) -> tuple[float, float]:
    """Per-axis parabola fit on log-heatmap around the integer peak.

    For a Gaussian peak the log is exactly a parabola, so this recovers the
    continuous centre. The offset is clamped to [-0.5, 0.5]; border peaks get 0.
    """
    h, w = hm.shape
    lg = lambda v: np.log(max(float(v), EPS))  # noqa: E731
    dx = dy = 0.0
    if 0 < x < w - 1:
        lf, c, r = lg(hm[y, x - 1]), lg(hm[y, x]), lg(hm[y, x + 1])
        den = lf - 2.0 * c + r
        if den < -EPS:
            dx = float(np.clip(0.5 * (lf - r) / den, -0.5, 0.5))
    if 0 < y < h - 1:
        u, c, d = lg(hm[y - 1, x]), lg(hm[y, x]), lg(hm[y + 1, x])
        den = u - 2.0 * c + d
        if den < -EPS:
            dy = float(np.clip(0.5 * (u - d) / den, -0.5, 0.5))
    return dx, dy


def decode_heatmaps(hm: np.ndarray, subpixel: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """hm: (N, K, H, W) -> coords (N, K, 2) in heatmap cells, scores (N, K)."""
    xy, score = argmax_2d(hm)
    if subpixel:
        n, k = hm.shape[:2]
        for i in range(n):
            for j in range(k):
                x, y = int(xy[i, j, 0]), int(xy[i, j, 1])
                dx, dy = subpixel_offset(hm[i, j], x, y)
                xy[i, j, 0] += dx
                xy[i, j, 1] += dy
    return xy, score


def heatmap_to_input(xy: np.ndarray, stride: float) -> np.ndarray:
    return (xy + 0.5) * stride - 0.5


def input_to_frame(xy: np.ndarray, in_wh, frame_wh) -> np.ndarray:
    sx = frame_wh[0] / in_wh[0]
    sy = frame_wh[1] / in_wh[1]
    out = np.empty_like(xy, dtype=np.float64)
    out[..., 0] = (xy[..., 0] + 0.5) * sx - 0.5
    out[..., 1] = (xy[..., 1] + 0.5) * sy - 0.5
    return out


def frame_to_input(xy: np.ndarray, in_wh, frame_wh) -> np.ndarray:
    sx = in_wh[0] / frame_wh[0]
    sy = in_wh[1] / frame_wh[1]
    out = np.empty_like(xy, dtype=np.float64)
    out[..., 0] = (xy[..., 0] + 0.5) * sx - 0.5
    out[..., 1] = (xy[..., 1] + 0.5) * sy - 0.5
    return out
