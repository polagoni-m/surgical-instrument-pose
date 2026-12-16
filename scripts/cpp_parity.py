"""End-to-end parity on full-resolution frames: PyTorch pipeline vs the C++ CLI.

    python scripts/cpp_parity.py --ckpt runs/fpn_limbs/best.pt --cli build/cpp/sipose_cli \
        --onnx models/sipose_fpn_limbs.onnx --zips data/zips --seqs 000024 000029 --out results/cpp_parity.json

For each sequence, a few left-view frames are decoded from the zip (temporary copy of
the video), saved as lossless PNG, and run through
  (a) Python: sipose.preprocess -> PyTorch FP32 -> sipose.decode
  (b) C++:    sipose_cli (stb_image -> C++ preprocess -> ONNX Runtime CPU -> C++ decode)
The report gives the keypoint shift between (a) and (b) in frame pixels.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_onnx import load  # noqa: E402

from sipose.decode import decode_heatmaps, heatmap_to_input, input_to_frame  # noqa: E402
from sipose.preprocess import IN_H, IN_W, preprocess  # noqa: E402
from sipose.skeleton import KEYPOINT_NAMES  # noqa: E402


def extract_frames(zip_path: Path, frames: list[int], out_dir: Path) -> list[Path]:
    seq = zip_path.stem
    out = []
    with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(zip_path) as zf:
        zf.extract(f"{seq}/regular/left_video.mp4", td)
        cap = cv2.VideoCapture(str(Path(td) / seq / "regular" / "left_video.mp4"))
        f = 0
        while frames and f <= max(frames):
            ok, img = cap.read()
            if not ok:
                break
            if f in frames:
                p = out_dir / f"{seq}_left_{f:04d}.png"
                cv2.imwrite(str(p), img)
                out.append(p)
            f += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--cli", type=Path, required=True)
    ap.add_argument("--zips", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[100, 500, 900])
    ap.add_argument("--frame-dir", type=Path, default=Path("build/frames"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.frame_dir.mkdir(parents=True, exist_ok=True)
    pngs = []
    for s in a.seqs:
        pngs += extract_frames(a.zips / f"{s}.zip", a.frames, a.frame_dir)
    model = load(a.ckpt)
    cli = subprocess.run([str(a.cli), "--model", str(a.onnx), *map(str, pngs)], check=True, capture_output=True, text=True)
    cpp = json.loads(cli.stdout)
    shifts = []
    for p, rec in zip(pngs, cpp, strict=True):
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            hm = model(torch.from_numpy(preprocess(rgb)[None])).numpy()
        xy, _ = decode_heatmaps(hm)
        py = input_to_frame(heatmap_to_input(xy[0], IN_W / hm.shape[-1]), (IN_W, IN_H), (rgb.shape[1], rgb.shape[0]))
        cc = np.array([rec["keypoints"][n][:2] for n in KEYPOINT_NAMES])
        shifts.append(np.linalg.norm(py - cc, axis=-1))
    d = np.stack(shifts)
    rep = {
        "n_frames": len(pngs),
        "frame_size": [int(rgb.shape[1]), int(rgb.shape[0])],
        "frames": [p.name for p in pngs],
        "keypoint_shift_frame_px": {"mean": float(d.mean()), "max": float(d.max())},
        "cpp_stage_ms_first_frame": cpp[0]["ms"],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
