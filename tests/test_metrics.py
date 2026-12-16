import numpy as np
import pytest

from sipose.metrics import evaluate, keypoint_errors, pck


def test_errors_and_mask():
    gt = np.zeros((2, 3, 2))
    pred = np.zeros((2, 3, 2))
    pred[0, 0] = (3, 4)  # 5 px
    pred[1, 2] = (6, 8)  # 10 px
    valid = np.array([[True, True, False], [True, True, True]])
    err = keypoint_errors(pred, gt, valid)
    assert err[0, 0] == pytest.approx(5.0)
    assert np.isnan(err[0, 2])
    assert err[1, 2] == pytest.approx(10.0)


def test_pck_thresholds_inclusive():
    err = np.array([[1.0, 5.0, 10.0, np.nan]])
    assert pck(err, 5.0) == pytest.approx(2 / 3)
    assert pck(err, 10.0) == pytest.approx(1.0)
    assert pck(err, 0.5) == 0.0


def test_evaluate_report():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0, 100, (50, 4, 2))
    pred = gt + np.array([2.0, 0.0])  # every error is exactly 2 px
    valid = np.ones((50, 4), bool)
    valid[:, 3] = False
    rep = evaluate(pred, gt, valid, names=list("abcd"), thresholds=(1.0, 2.5))
    assert rep.n_annotated == 150
    assert rep.mean_err == pytest.approx(2.0)
    assert rep.pck[1.0] == 0.0 and rep.pck[2.5] == 1.0
    assert rep.per_keypoint[3]["n"] == 0
    d = rep.to_dict()
    assert d["pck"]["2.5"] == 1.0


def test_shape_mismatch():
    with pytest.raises(ValueError):
        keypoint_errors(np.zeros((1, 2, 2)), np.zeros((1, 3, 2)), np.ones((1, 2), bool))
