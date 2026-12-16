"""Make FP16 and INT8 variants of an exported FP32 model.

    python scripts/quantize.py --onnx models/sipose_fpn_limbs.onnx --cache ~/data/surgpose/cache

FP16: weights and activations converted with keep_io_types (float32 in/out), for the CUDA EP.
INT8: static QDQ quantisation (per-channel weights, MinMax calibration on 128 VALIDATION
frames, never test frames), for the CPU EP.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers.float16 import convert_float_to_float16

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sipose.data import SurgPoseCache, load_split  # noqa: E402
from sipose.preprocess import normalize  # noqa: E402


class Reader(CalibrationDataReader):
    def __init__(self, images: np.ndarray):
        self.it = iter(images)

    def get_next(self):
        img = next(self.it, None)
        return None if img is None else {"image": normalize(img)[None]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("configs/split.json"))
    ap.add_argument("--n-calib", type=int, default=128)
    a = ap.parse_args()
    f16 = a.onnx.with_name(a.onnx.stem + "_fp16.onnx")
    onnx.save(convert_float_to_float16(onnx.load(str(a.onnx)), keep_io_types=True), str(f16))
    print("wrote", f16)
    cache = SurgPoseCache(a.cache, load_split(a.split)["val"])
    idx = np.random.default_rng(0).choice(len(cache), size=min(a.n_calib, len(cache)), replace=False)
    pre = a.onnx.with_name(a.onnx.stem + "_pre.onnx")
    quant_pre_process(str(a.onnx), str(pre))
    i8 = a.onnx.with_name(a.onnx.stem + "_int8.onnx")
    quantize_static(
        str(pre),
        str(i8),
        Reader(cache.images[np.sort(idx)]),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    pre.unlink()
    print("wrote", i8)


if __name__ == "__main__":
    main()
