"""Qualitative figure: ground truth vs prediction on a few test frames.

    python scripts/visualize.py --cache data/cache --pred results/fpn_limbs/pred_test.npy --out results/plots/qualitative.png

Frames are SurgPose images (CC BY 4.0, Wu et al. 2025), downscaled to 448x320.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sipose.data import SurgPoseCache, load_split  # noqa: E402
from sipose.decode import frame_to_input  # noqa: E402
from sipose.preprocess import IN_H, IN_W  # noqa: E402
from sipose.skeleton import LIMBS  # noqa: E402


def draw(img, xy, valid, color, r=3):
    for a, b in LIMBS:
        if valid[a] and valid[b]:
            cv2.line(img, tuple(np.round(xy[a]).astype(int)), tuple(np.round(xy[b]).astype(int)), color, 1, cv2.LINE_AA)
    for p, v in zip(xy, valid, strict=True):
        if v:
            cv2.circle(img, tuple(np.round(p).astype(int)), r, color, -1, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("configs/split.json"))
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    cache = SurgPoseCache(a.cache, load_split(a.split)["test"])
    pred = np.load(a.pred)
    idx = np.linspace(0, len(cache) - 1, a.n + 2).astype(int)[1:-1]
    tiles = []
    for i in idx:
        img = cv2.cvtColor(cache.images[i], cv2.COLOR_RGB2BGR).copy()
        wh = cache.meta[i][3]
        draw(img, frame_to_input(cache.kpts[i].astype(float), (IN_W, IN_H), wh), cache.valid[i], (80, 220, 80), 4)
        draw(img, frame_to_input(pred[i], (IN_W, IN_H), wh), np.ones(10, bool), (60, 60, 255), 2)
        s, v, f, _ = cache.meta[i]
        cv2.putText(img, f"seq {s} {v} f{f}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    cols = 3
    rows = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(len(tiles) // cols)]
    grid = np.vstack(rows)
    cv2.putText(
        grid,
        "green: ground truth   red: prediction",
        (6, grid.shape[0] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), cv2.resize(grid, (grid.shape[1] * 2 // 3, grid.shape[0] * 2 // 3), interpolation=cv2.INTER_AREA))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
