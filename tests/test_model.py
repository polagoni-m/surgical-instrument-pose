import numpy as np
import onnxruntime as ort
import pytest
import torch

from sipose.model import PoseNet, RegressNet, build_model


@pytest.mark.parametrize("arch", ["deconv", "fpn"])
def test_heatmap_shapes(arch):
    m = PoseNet(10, num_limbs=8, arch=arch, width=32, pretrained=False).eval()
    out = m(torch.zeros(2, 3, 320, 448))
    assert out["heatmaps"].shape == (2, 10, 80, 112)
    assert out["limbs"].shape == (2, 16, 80, 112)
    m.export_mode = True
    assert m(torch.zeros(1, 3, 320, 448)).shape == (1, 10, 80, 112)


def test_regress_shapes_in_unit_range():
    out = RegressNet(10, pretrained=False).eval()(torch.zeros(3, 3, 320, 448))["coords"]
    assert out.shape == (3, 10, 2) and out.min() >= 0 and out.max() <= 1


def test_build_model_limb_switch():
    assert build_model({"model": "fpn", "limb_weight": 0.0}, 10, 8, pretrained=False).limb_head is None
    assert build_model({"model": "fpn", "limb_weight": 1.0}, 10, 8, pretrained=False).limb_head is not None


def test_onnx_parity_cpu(tmp_path):
    """PyTorch vs ONNX Runtime (CPU EP) on an untrained network: max abs diff of heatmaps."""
    from export_onnx import export

    torch.manual_seed(0)
    m = PoseNet(10, num_limbs=8, arch="fpn", width=32, pretrained=False).eval()
    m.export_mode = True
    p = tmp_path / "m.onnx"
    export(m, p)
    x = np.random.default_rng(0).standard_normal((2, 3, 320, 448)).astype(np.float32)
    with torch.no_grad():
        ref = m(torch.from_numpy(x)).numpy()
    got = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"image": x})[0]
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 1e-4
