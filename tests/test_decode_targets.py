import numpy as np
import pytest

from sipose.decode import decode_heatmaps, frame_to_input, heatmap_to_input, input_to_frame
from sipose.skeleton import KEYPOINT_NAMES, LIMBS, NUM_KPTS
from sipose.targets import gaussian_heatmaps, input_to_heatmap, limb_fields


@pytest.mark.parametrize("x,y", [(10.3, 7.8), (40.0, 20.0), (55.45, 33.2)])
def test_subpixel_recovers_gaussian_centre(x, y):
    hm = gaussian_heatmaps(np.array([[x, y]]), np.array([True]), (80, 112), sigma=2.0)[None]
    xy_arg, _ = decode_heatmaps(hm, subpixel=False)
    xy_sub, score = decode_heatmaps(hm, subpixel=True)
    assert np.abs(xy_sub[0, 0] - [x, y]).max() < 0.02
    assert np.abs(xy_arg[0, 0] - [x, y]).max() <= 0.5 + 1e-9
    assert score[0, 0] > 0.9


def test_missing_keypoint_gives_zero_map():
    hm = gaussian_heatmaps(np.array([[5.0, 5.0], [9.0, 9.0]]), np.array([True, False]), (16, 16))
    assert hm[1].max() == 0.0 and hm[0].max() == pytest.approx(1.0)


def test_coordinate_roundtrip():
    xy = np.array([[0.0, 0.0], [1399.0, 985.0], [700.2, 400.7]])
    back = input_to_frame(frame_to_input(xy, (448, 320), (1400, 986)), (448, 320), (1400, 986))
    np.testing.assert_allclose(back, xy, atol=1e-9)
    u = np.array([[17.0, 33.0]])
    np.testing.assert_allclose(heatmap_to_input(input_to_heatmap(u, 4), 4), u, atol=1e-12)


def test_limb_field_unit_vectors_and_mask():
    xy = np.zeros((NUM_KPTS, 2))
    xy[0] = (10, 10)
    xy[1] = (30, 10)  # limb 0: horizontal, +x
    valid = np.zeros(NUM_KPTS, bool)
    valid[[0, 1]] = True
    f, m = limb_fields(xy, valid, LIMBS, (40, 50), width=1.5)
    assert m[0].min() == 1.0 and m[1:].max() == 0.0
    on = f[0] != 0
    assert on.sum() > 20
    np.testing.assert_allclose(f[0][on], 1.0)
    np.testing.assert_allclose(f[1][on], 0.0)
    assert f[0][10, 20] == 1.0 and f[0][20, 20] == 0.0


def test_skeleton_layout():
    assert NUM_KPTS == 10 and len(KEYPOINT_NAMES) == 10
    assert all(0 <= a < NUM_KPTS and 0 <= b < NUM_KPTS for a, b in LIMBS)
