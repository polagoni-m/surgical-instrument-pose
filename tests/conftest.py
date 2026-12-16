import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def tiny_cache(tmp_path):
    """Two synthetic sequences x two views, 4 frames each, written in the build_cache.py format."""
    from sipose.preprocess import IN_H, IN_W

    rng = np.random.default_rng(0)
    for seq in ("000100", "000101"):
        for view in ("left", "right"):
            imgs = rng.integers(0, 256, (4, IN_H, IN_W, 3), dtype=np.uint8)
            kpts = rng.uniform([100, 100], [1300, 880], (4, 10, 2)).astype(np.float32)
            valid = np.ones((4, 10), bool)
            valid[0, 3] = False
            np.savez(
                tmp_path / f"{seq}_{view}.npz",
                images=imgs,
                kpts=kpts,
                valid=valid,
                frame_idx=np.arange(0, 32, 8),
                frame_wh=np.array([1400, 986]),
            )
    return tmp_path
