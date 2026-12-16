"""Deterministic preprocessing shared by training, export checks and the C++ service.

Pipeline (cpp/src/preprocess.cpp implements the identical arithmetic):
  1. RGB uint8 frame (H0, W0, 3)
  2. bilinear resize to (IN_H, IN_W), half-pixel centres, edge clamp, float32 math
  3. round-half-up to uint8   (this is what the training cache stores)
  4. NCHW float32: (v / 255 - mean) / std
"""

from __future__ import annotations

import numpy as np

IN_W, IN_H = 448, 320
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _axis(n_out: int, n_in: int):
    scale = np.float32(n_in) / np.float32(n_out)
    src = (np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * scale - np.float32(0.5)
    src = np.clip(src, np.float32(0.0), np.float32(n_in - 1))
    i0 = np.floor(src).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w = (src - i0.astype(np.float32)).astype(np.float32)
    return i0, i1, w


def resize_bilinear_u8(img: np.ndarray, out_w: int = IN_W, out_h: int = IN_H) -> np.ndarray:
    """uint8 (H, W, C) -> uint8 (out_h, out_w, C)."""
    if img.dtype != np.uint8 or img.ndim != 3:
        raise ValueError("expected uint8 HxWxC")
    h, w = img.shape[:2]
    x0, x1, wx = _axis(out_w, w)
    y0, y1, wy = _axis(out_h, h)
    f = img.astype(np.float32)
    top = f[y0][:, x0] * (1 - wx)[None, :, None] + f[y0][:, x1] * wx[None, :, None]
    bot = f[y1][:, x0] * (1 - wx)[None, :, None] + f[y1][:, x1] * wx[None, :, None]
    out = top * (1 - wy)[:, None, None] + bot * wy[:, None, None]
    return np.floor(out + np.float32(0.5)).clip(0, 255).astype(np.uint8)


def normalize(img_u8: np.ndarray) -> np.ndarray:
    """uint8 (H, W, 3) RGB -> float32 (3, H, W)."""
    x = img_u8.astype(np.float32) / np.float32(255.0)
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def preprocess(frame_rgb: np.ndarray) -> np.ndarray:
    return normalize(resize_bilinear_u8(frame_rgb))
