import json
from pathlib import Path

import numpy as np
import torch

from build_cache import parse_keypoints
from sipose.data import PoseDataset, SurgPoseCache
from sipose.decode import decode_heatmaps, frame_to_input, heatmap_to_input

FIX = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[1]


def test_parse_keypoints_fixture():
    k, v = parse_keypoints(FIX / "keypoints_tiny.yaml", 3, (1400, 986))
    assert k.shape == (3, 10, 2) and v.shape == (3, 10)
    assert v[0].all()
    np.testing.assert_allclose(k[0, 5], (900, 500))  # label 8 -> psm3_shaft (index 5)
    assert not v[1, 1]  # null
    assert not v[1, 3]  # x=1500 is outside a 1400-px frame
    assert not v[2].any()  # empty frame


def test_split_is_disjoint_and_by_sequence():
    s = json.loads((ROOT / "configs" / "split.json").read_text())
    tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
    assert tr and va and te
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_cache_and_eval_dataset(tiny_cache):
    c = SurgPoseCache(tiny_cache, ["000100", "000101"])
    assert len(c) == 16
    ds = PoseDataset(c, train=False)
    s = ds[0]
    assert s["image"].shape == (3, 320, 448)
    assert s["heatmaps"].shape == (10, 80, 112)
    assert s["limbs"].shape == (16, 80, 112) and s["limb_mask"].shape == (8, 80, 112)
    assert not bool(s["valid"][3]) and s["heatmaps"][3].max() == 0
    # heatmap peaks decode back to the annotated keypoints (within the sub-pixel fit error)
    xy, _ = decode_heatmaps(s["heatmaps"][None].numpy())
    exp = frame_to_input(c.kpts[0].astype(float), (448, 320), (1400, 986))
    ok = s["valid"].numpy()
    assert np.abs(heatmap_to_input(xy[0], 4)[ok] - exp[ok]).max() < 0.2


def test_train_augmentation_consistent(tiny_cache):
    c = SurgPoseCache(tiny_cache, ["000100"], views=("left",))
    # paint a bright dot at keypoint 0 so we can check that image and label move together
    xy = frame_to_input(c.kpts[1].astype(float), (448, 320), (1400, 986))
    c.images[1][:] = 0
    x0, y0 = np.round(xy[0]).astype(int)
    c.images[1][y0 - 2 : y0 + 3, x0 - 2 : x0 + 3] = 255
    ds = PoseDataset(c, train=True, with_limbs=False, seed=3)
    s = ds[1]
    if bool(s["valid"][0]):
        img = s["image"].numpy().sum(0)
        py, px = np.unravel_index(img.argmax(), img.shape)
        assert np.hypot(px - s["coords_in"][0, 0].item(), py - s["coords_in"][0, 1].item()) < 3.0
    assert isinstance(s["image"], torch.Tensor)
