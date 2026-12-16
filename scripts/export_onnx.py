"""Export a heatmap checkpoint to ONNX (heatmaps only; the limb head is training-only)
and check PyTorch vs ONNX Runtime parity on real cached frames.

    python scripts/export_onnx.py --ckpt runs/fpn_limbs/best.pt --out models/sipose_fpn.onnx \
        --cache ~/data/surgpose/cache --report results/parity.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sipose.data import SurgPoseCache, load_split  # noqa: E402
from sipose.decode import decode_heatmaps  # noqa: E402
from sipose.model import build_model  # noqa: E402
from sipose.preprocess import IN_H, IN_W, normalize  # noqa: E402
from sipose.skeleton import NUM_KPTS, NUM_LIMBS  # noqa: E402


def load(ckpt: Path):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"], NUM_KPTS, NUM_LIMBS, pretrained=False)
    model.load_state_dict(ck["state"])
    model.eval()
    model.export_mode = True
    return model


def export(model, out: Path, opset: int = 17) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.zeros(1, 3, IN_H, IN_W)
    torch.onnx.export(
        model,
        x,
        str(out),
        input_names=["image"],
        output_names=["heatmaps"],
        dynamic_axes={"image": {0: "batch"}, "heatmaps": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--split", type=Path, default=Path("configs/split.json"))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    model = load(a.ckpt)
    export(model, a.out)
    print(f"exported {a.out} ({a.out.stat().st_size / 2**20:.1f} MiB)")
    if a.cache is None:
        return
    cache = SurgPoseCache(a.cache, load_split(a.split)["test"])
    idx = np.linspace(0, len(cache) - 1, a.n).astype(int)
    x = np.stack([normalize(cache.images[i]) for i in idx])
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    rep = {"n_frames": int(len(idx)), "input_shape": list(x.shape)}
    variants = [("fp32_cpu", a.out, ["CPUExecutionProvider"])]
    ref_xy, _ = decode_heatmaps(ref, subpixel=True)
    for name, path, prov in variants:
        sess = ort.InferenceSession(str(path), providers=prov)
        got = np.concatenate([sess.run(None, {"image": x[i : i + 8]})[0] for i in range(0, len(x), 8)])
        xy, _ = decode_heatmaps(got.astype(np.float32), subpixel=True)
        d = np.linalg.norm(xy - ref_xy, axis=-1) * 4.0  # heatmap cells -> input pixels
        rep[name] = {
            "providers": sess.get_providers(),
            "heatmap_max_abs_diff": float(np.abs(got - ref).max()),
            "heatmap_mean_abs_diff": float(np.abs(got - ref).mean()),
            "keypoint_max_shift_input_px": float(d.max()),
            "keypoint_mean_shift_input_px": float(d.mean()),
        }
        print(name, json.dumps(rep[name]))
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
