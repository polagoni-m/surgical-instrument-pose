"""Write fixtures for the C++ parity tests (cpp/tests/test_engine.cpp).

    python scripts/make_cpp_fixture.py --out build/fixture [--onnx models/sipose_fpn_limbs.onnx] [--frame f.png]

Without --onnx a small randomly initialised network is exported (enough to test
numerics, used in CI). Without --frame a smooth synthetic 1400x986 image is used.
Files: model.onnx, frame.png, preproc.f32, heatmaps.f32, keypoints.txt, shape.txt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_onnx import export  # noqa: E402
from sipose.decode import decode_heatmaps, heatmap_to_input, input_to_frame  # noqa: E402
from sipose.model import PoseNet  # noqa: E402
from sipose.preprocess import IN_H, IN_W, preprocess  # noqa: E402


def synthetic_frame(w=1400, h=986, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--onnx", type=Path)
    ap.add_argument("--frame", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model_path = a.out / "model.onnx"
    if a.onnx:
        shutil.copy(a.onnx, model_path)
    else:
        torch.manual_seed(0)
        m = PoseNet(10, 0, arch="fpn", width=32, pretrained=False).eval()
        m.export_mode = True
        export(m, model_path)
    if a.frame:
        rgb = cv2.cvtColor(cv2.imread(str(a.frame)), cv2.COLOR_BGR2RGB)
    else:
        rgb = synthetic_frame()
    cv2.imwrite(str(a.out / "frame.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    x = preprocess(rgb)[None]
    x.astype(np.float32).tofile(a.out / "preproc.f32")
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    hm = sess.run(None, {"image": x})[0].astype(np.float32)
    hm.tofile(a.out / "heatmaps.f32")
    (a.out / "shape.txt").write_text(" ".join(str(s) for s in hm.shape[1:]) + "\n")
    xy, score = decode_heatmaps(hm, subpixel=True)
    fr = input_to_frame(heatmap_to_input(xy, IN_W / hm.shape[-1]), (IN_W, IN_H), (rgb.shape[1], rgb.shape[0]))
    with open(a.out / "keypoints.txt", "w") as f:
        for (px, py), s in zip(fr[0], score[0], strict=True):
            f.write(f"{px:.6f} {py:.6f} {s:.6f}\n")
    print(f"fixture written to {a.out}")


if __name__ == "__main__":
    main()
