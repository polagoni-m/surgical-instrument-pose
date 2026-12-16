from types import SimpleNamespace

import numpy as np

from sipose.evaluation import score, tip_swap_invariant


def test_tip_swap_invariant_only_swaps_when_better():
    gt = np.zeros((2, 10, 2))
    gt[:, 3] = (100, 0)  # psm1 tip_a
    gt[:, 4] = (0, 100)  # psm1 tip_b
    pred = gt.copy()
    pred[0, 3], pred[0, 4] = gt[0, 4], gt[0, 3]  # frame 0: tips swapped
    cache = SimpleNamespace(kpts=gt, valid=np.ones((2, 10), bool))
    fixed = tip_swap_invariant(pred, cache)
    np.testing.assert_allclose(fixed, gt)
    assert score(pred, cache).mean_err > 0
    assert score(fixed, cache).mean_err == 0
    np.testing.assert_allclose(pred[1], gt[1])  # input untouched for the correct frame
