"""Decode SurgPose videos into a compact training cache.

For each sequence zip (data/zips/NNNNNN.zip) and each stereo view, every
``--step``-th frame is decoded, resized with ``sipose.preprocess.resize_bilinear_u8``
(the exact resize the C++ service uses) and stored with its keypoints in
ORIGINAL frame pixels:

    <cache>/<seq>_<view>.npz : images (N, 320, 448, 3) uint8 RGB,
                               kpts (N, 10, 2) float32, valid (N, 10) bool,
                               frame_idx (N,), frame_wh (2,)

Only the regular (white-light) videos and keypoint YAMLs are extracted; the
extracted videos are deleted after decoding to save disk.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sipose.preprocess import resize_bilinear_u8  # noqa: E402
from sipose.skeleton import ARMS, SURGPOSE_IDS  # noqa: E402

LABEL_IDS = [i for arm in ARMS for i in SURGPOSE_IDS[arm]]


def parse_keypoints(path: Path, n_frames: int, frame_wh) -> tuple[np.ndarray, np.ndarray]:
    raw = yaml.safe_load(path.read_text())
    kpts = np.zeros((n_frames, len(LABEL_IDS), 2), np.float32)
    valid = np.zeros((n_frames, len(LABEL_IDS)), bool)
    for f in range(n_frames):
        entry = raw.get(f) if isinstance(raw, dict) else raw[f]
        if not entry:
            continue
        for j, lid in enumerate(LABEL_IDS):
            v = entry.get(lid)
            if v is None:
                continue
            x, y = float(v[0]), float(v[1])
            if 0 <= x < frame_wh[0] and 0 <= y < frame_wh[1]:
                kpts[f, j] = (x, y)
                valid[f, j] = True
    return kpts, valid


def process(zip_path: Path, work: Path, cache: Path, step: int) -> None:
    seq = zip_path.stem
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".yaml") and "keypoints" in n or n.startswith(f"{seq}/regular/")]
        for n in names:
            zf.extract(n, work)
    root = work / seq
    for view in ("left", "right"):
        out = cache / f"{seq}_{view}.npz"
        if out.exists():
            continue
        cap = cv2.VideoCapture(str(root / "regular" / f"{view}_video.mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        kpts, valid = parse_keypoints(root / f"keypoints_{view}.yaml", n, wh)
        imgs, idx = [], []
        f = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if f % step == 0 and f < n:
                imgs.append(resize_bilinear_u8(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                idx.append(f)
            f += 1
        idx = np.array(idx)
        np.savez(out, images=np.stack(imgs), kpts=kpts[idx], valid=valid[idx], frame_idx=idx, frame_wh=np.array(wh))
        print(
            f"{seq} {view}: decoded {f} frames (header {n}), kept {len(idx)}, size {wh}, "
            f"annotated kpts {int(valid[idx].sum())}/{valid[idx].size}",
            flush=True,
        )
    shutil.rmtree(root)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--seqs", nargs="*", default=None)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    work = a.cache / "_work"
    zips = sorted(a.zips.glob("[0-9]*.zip"))
    if a.seqs:
        zips = [z for z in zips if z.stem in a.seqs]
    for z in zips:
        process(z, work, a.cache, a.step)


if __name__ == "__main__":
    main()
