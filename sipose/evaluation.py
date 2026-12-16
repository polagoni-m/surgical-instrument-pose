"""Inference over a cache split + scoring in original-frame pixels."""

from __future__ import annotations

import numpy as np
import torch

from .decode import decode_heatmaps, heatmap_to_input, input_to_frame
from .metrics import KeypointReport, evaluate
from .preprocess import IN_H, IN_W, normalize
from .skeleton import ARMS, KEYPOINT_NAMES, PART_NAMES

STRIDE = 4


@torch.no_grad()
def raw_outputs(model, cache, dev, batch: int = 32):
    """Yield (index_slice, output) for each batch of the cache (no augmentation)."""
    model.eval()
    for s in range(0, len(cache), batch):
        idx = range(s, min(s + batch, len(cache)))
        x = torch.from_numpy(np.stack([normalize(cache.images[i]) for i in idx])).to(dev)
        yield idx, model(x)


def predict(model, cache, cfg, dev, subpixel: bool = True) -> np.ndarray:
    """Return predicted keypoints in original frame pixels, (N, K, 2)."""
    out = np.zeros((len(cache), len(KEYPOINT_NAMES), 2))
    for idx, o in raw_outputs(model, cache, dev):
        if cfg["model"] == "regress":
            c = o["coords"].float().cpu().numpy() * np.array([IN_W, IN_H]) - 0.5
        else:
            hm = o["heatmaps"].float().cpu().numpy()
            xy, _ = decode_heatmaps(hm, subpixel=subpixel)
            c = heatmap_to_input(xy, STRIDE)
        for r, i in enumerate(idx):
            out[i] = input_to_frame(c[r], (IN_W, IN_H), cache.meta[i][3])
    return out


def score(pred: np.ndarray, cache) -> KeypointReport:
    return evaluate(pred, cache.kpts, cache.valid, names=KEYPOINT_NAMES)


def tip_swap_invariant(pred: np.ndarray, cache) -> np.ndarray:
    """Copy of ``pred`` where, per arm, tip_a/tip_b are swapped if that lowers the summed tip error.

    The two jaw tips are near-symmetric; this isolates "found the tips" from
    "assigned the right jaw label" and is reported separately, never as the headline.
    """
    p = pred.copy()
    ta, tb = PART_NAMES.index("tip_a"), PART_NAMES.index("tip_b")
    for arm_i in range(len(ARMS)):
        a, b = 5 * arm_i + ta, 5 * arm_i + tb
        both = cache.valid[:, a] & cache.valid[:, b]
        e_keep = np.linalg.norm(p[:, a] - cache.kpts[:, a], axis=-1) + np.linalg.norm(p[:, b] - cache.kpts[:, b], axis=-1)
        e_swap = np.linalg.norm(p[:, b] - cache.kpts[:, a], axis=-1) + np.linalg.norm(p[:, a] - cache.kpts[:, b], axis=-1)
        sw = both & (e_swap < e_keep)
        p[sw, a], p[sw, b] = pred[sw, b], pred[sw, a]
    return p
