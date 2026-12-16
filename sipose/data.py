"""Dataset over the npz cache written by scripts/build_cache.py.

Splits are by SEQUENCE (both stereo views of a sequence always land in the same
split), so no frame of a test trajectory is ever seen in training.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .decode import frame_to_input
from .preprocess import IN_H, IN_W, normalize
from .skeleton import LIMBS
from .targets import gaussian_heatmaps, input_to_heatmap, limb_fields


def load_split(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


class SurgPoseCache:
    """Loads the npz files of a list of sequences into memory (uint8, ~430 KB/frame)."""

    def __init__(self, cache_dir: Path | str, seqs, views=("left", "right")):
        imgs, kpts, valid, meta = [], [], [], []
        for s in seqs:
            for v in views:
                p = Path(cache_dir) / f"{s}_{v}.npz"
                if not p.exists():
                    raise FileNotFoundError(p)
                z = np.load(p)
                imgs.append(z["images"])
                kpts.append(z["kpts"])
                valid.append(z["valid"])
                wh = tuple(int(t) for t in z["frame_wh"])
                meta += [(s, v, int(f), wh) for f in z["frame_idx"]]
        self.images = np.concatenate(imgs)
        self.kpts = np.concatenate(kpts)
        self.valid = np.concatenate(valid)
        self.meta = meta

    def __len__(self):
        return len(self.meta)


def _random_affine(rng: np.random.Generator, scale=0.15, rot=15.0, trans=0.08) -> np.ndarray:
    s = 1.0 + rng.uniform(-scale, scale)
    a = np.deg2rad(rng.uniform(-rot, rot))
    tx, ty = rng.uniform(-trans, trans) * IN_W, rng.uniform(-trans, trans) * IN_H
    cx, cy = (IN_W - 1) / 2, (IN_H - 1) / 2
    c, si = s * np.cos(a), s * np.sin(a)
    return np.array([[c, -si, cx - c * cx + si * cy + tx], [si, c, cy - si * cx - c * cy + ty]], np.float64)


class PoseDataset(Dataset):
    def __init__(
        self,
        cache: SurgPoseCache,
        train: bool,
        stride: int = 4,
        sigma: float = 2.0,
        limb_width: float = 1.5,
        with_limbs: bool = True,
        seed: int = 0,
    ):
        self.c = cache
        self.train = train
        self.stride = stride
        self.sigma = sigma
        self.limb_width = limb_width
        self.with_limbs = with_limbs
        self.hw = (IN_H // stride, IN_W // stride)
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        img = self.c.images[i]
        _, _, _, wh = self.c.meta[i]
        xy = frame_to_input(self.c.kpts[i].astype(np.float64), (IN_W, IN_H), wh)
        valid = self.c.valid[i].copy()
        if self.train:
            rng = np.random.default_rng((self.seed, self.epoch, i))
            m = _random_affine(rng)
            img = cv2.warpAffine(img, m, (IN_W, IN_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            xy = xy @ m[:, :2].T + m[:, 2]
            inside = (xy[:, 0] >= 0) & (xy[:, 0] <= IN_W - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= IN_H - 1)
            valid &= inside
            # photometric jitter (brightness / contrast / per-channel gain)
            f = img.astype(np.float32)
            f = f * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)
            f = f * rng.uniform(0.9, 1.1, size=3)
            img = np.clip(f, 0, 255).astype(np.uint8)
        x = torch.from_numpy(normalize(img))
        xy_hm = input_to_heatmap(xy, self.stride)
        sample = {
            "image": x,
            "heatmaps": torch.from_numpy(gaussian_heatmaps(xy_hm, valid, self.hw, self.sigma)),
            "coords_in": torch.from_numpy(xy.astype(np.float32)),
            "valid": torch.from_numpy(valid),
            "index": i,
        }
        if self.with_limbs:
            f, m = limb_fields(xy_hm, valid, LIMBS, self.hw, self.limb_width)
            sample["limbs"] = torch.from_numpy(f)
            sample["limb_mask"] = torch.from_numpy(m)
        return sample
