"""Score the C++ inference path (sipose_eval) on the test split, for several model variants.

    python scripts/eval_cpp.py --bin build/cpp/sipose_eval --cache ~/data/surgpose/cache \
        --variant fp32_cpu:models/sipose.onnx:cpu --variant fp16_cuda:models/sipose_fp16.onnx:cuda \
        --torch-pred results/fpn_limbs/pred_test.npy --out results/cpp_eval.json

For each variant: dump test images once (raw uint8), run the C++ binary, map its
input-pixel outputs to frame pixels, and report the same metrics as the PyTorch
evaluation plus the drift (keypoint shift) relative to the PyTorch predictions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sipose.data import SurgPoseCache, load_split  # noqa: E402
from sipose.decode import input_to_frame  # noqa: E402
from sipose.evaluation import score  # noqa: E402
from sipose.preprocess import IN_H, IN_W  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("configs/split.json"))
    ap.add_argument("--split-name", default="test")
    ap.add_argument("--variant", action="append", required=True, help="name:model.onnx:cpu|cuda")
    ap.add_argument("--torch-pred", type=Path)
    ap.add_argument("--work", type=Path, default=Path("build/eval_cpp"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cache = SurgPoseCache(a.cache, load_split(a.split)[a.split_name])
    a.work.mkdir(parents=True, exist_ok=True)
    dump = a.work / f"{a.split_name}_images.u8"
    np.ascontiguousarray(cache.images).tofile(dump)
    n = len(cache)
    ref = np.load(a.torch_pred) if a.torch_pred else None
    res = {"split": a.split_name, "n_frames": n}
    for spec in a.variant:
        name, model, dev = spec.split(":")
        outp = a.work / f"{name}.f32"
        cmd = [str(a.bin), "--model", model, "--images", str(dump), "--n", str(n), "--out", str(outp), "--device", dev]
        log = subprocess.run(cmd, check=True, capture_output=True, text=True)
        raw = np.fromfile(outp, dtype=np.float32).reshape(n, -1, 3)
        pred = np.stack([input_to_frame(raw[i, :, :2].astype(np.float64), (IN_W, IN_H), cache.meta[i][3]) for i in range(n)])
        rep = score(pred, cache).to_dict()
        entry = {"model": Path(model).name, "device": dev, "stdout": log.stdout.strip(), "metrics": rep}
        if ref is not None:
            d = np.linalg.norm(pred - ref, axis=-1)
            entry["shift_vs_pytorch_px"] = {"mean": float(d.mean()), "p99": float(np.percentile(d, 99)), "max": float(d.max())}
        res[name] = entry
        print(f"{name}: mean_err={rep['mean_err_px']:.3f}px pck={rep['pck']} shift={entry.get('shift_vs_pytorch_px')}")
    dump.unlink()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
