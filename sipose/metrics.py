"""Keypoint metrics: PCK at pixel thresholds, mean pixel error, per-keypoint breakdown.

All errors are measured in ORIGINAL frame pixels, only over keypoints that have a
ground-truth annotation (``valid`` mask). The heatmap decoder always emits a
location, so every annotated keypoint is scored (no "missed detections" escape).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULT_THRESHOLDS = (5.0, 10.0, 20.0, 40.0)


def keypoint_errors(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Euclidean error per (sample, keypoint); NaN where ``valid`` is False.

    pred, gt: (N, K, 2); valid: (N, K) bool.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if pred.shape != gt.shape or pred.shape[:2] != valid.shape:
        raise ValueError(f"shape mismatch: {pred.shape} {gt.shape} {valid.shape}")
    err = np.linalg.norm(pred - gt, axis=-1)
    err[~valid] = np.nan
    return err


def pck(err: np.ndarray, thr: float) -> float:
    """Fraction of annotated keypoints with error <= thr (NaN entries ignored)."""
    e = err[~np.isnan(err)]
    if e.size == 0:
        return float("nan")
    return float(np.mean(e <= thr))


@dataclass
class KeypointReport:
    n_samples: int
    n_annotated: int
    mean_err: float
    median_err: float
    pck: dict
    per_keypoint: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_samples": self.n_samples,
            "n_annotated": self.n_annotated,
            "mean_err_px": self.mean_err,
            "median_err_px": self.median_err,
            "pck": {f"{k:g}": v for k, v in self.pck.items()},
            "per_keypoint": self.per_keypoint,
        }


def evaluate(pred, gt, valid, names=None, thresholds=DEFAULT_THRESHOLDS) -> KeypointReport:
    err = keypoint_errors(pred, gt, valid)
    flat = err[~np.isnan(err)]
    k = err.shape[1]
    names = list(names) if names is not None else [f"kp{i}" for i in range(k)]
    per = []
    for j in range(k):
        ej = err[:, j]
        ej = ej[~np.isnan(ej)]
        per.append(
            {
                "name": names[j],
                "n": int(ej.size),
                "mean_err_px": float(ej.mean()) if ej.size else float("nan"),
                **{f"pck@{t:g}": pck(err[:, j : j + 1], t) for t in thresholds},
            }
        )
    return KeypointReport(
        n_samples=int(err.shape[0]),
        n_annotated=int(flat.size),
        mean_err=float(flat.mean()) if flat.size else float("nan"),
        median_err=float(np.median(flat)) if flat.size else float("nan"),
        pck={t: pck(err, t) for t in thresholds},
        per_keypoint=per,
    )
