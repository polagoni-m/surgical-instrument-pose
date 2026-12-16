r"""Keypoint layout used in this repo (a subset of SurgPose's 14 labels).

SurgPose labels 7 painted markers per instrument; markers 6/7 (PSM1) and 13/14
(PSM3) are only sparsely labelled and redundant, so we use the dense 5-point
skeleton per instrument:

    shaft --> wrist --> jaw_base --> tip_a
                                 \-> tip_b
"""

from __future__ import annotations

PART_NAMES = ("shaft", "wrist", "jaw_base", "tip_a", "tip_b")
# SurgPose label ids, in PART_NAMES order, per robot arm
SURGPOSE_IDS = {"psm1": (1, 2, 3, 4, 5), "psm3": (8, 9, 10, 11, 12)}
ARMS = ("psm1", "psm3")

KEYPOINT_NAMES = tuple(f"{arm}_{p}" for arm in ARMS for p in PART_NAMES)
NUM_KPTS = len(KEYPOINT_NAMES)  # 10

_LOCAL_LIMBS = ((0, 1), (1, 2), (2, 3), (2, 4))
LIMBS = tuple((a + 5 * i, b + 5 * i) for i in range(len(ARMS)) for a, b in _LOCAL_LIMBS)
NUM_LIMBS = len(LIMBS)  # 8
