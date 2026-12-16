"""Evaluate a trained checkpoint on a split; writes JSON metrics.

    python scripts/evaluate.py --ckpt runs/fpn_limbs/best.pt --cache ~/data/surgpose/cache \
        --split-name test --out results/fpn_limbs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sipose.data import SurgPoseCache, load_split  # noqa: E402
from sipose.evaluation import predict, score, tip_swap_invariant  # noqa: E402
from sipose.model import build_model  # noqa: E402
from sipose.skeleton import NUM_KPTS, NUM_LIMBS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("configs/split.json"))
    ap.add_argument("--split-name", default="test")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, NUM_KPTS, NUM_LIMBS, pretrained=False)
    model.load_state_dict(ck["state"])
    model.to(dev)
    cache = SurgPoseCache(a.cache, load_split(a.split)[a.split_name])
    res = {"split": a.split_name, "ckpt_epoch": ck["epoch"], "config": cfg}
    a.out.mkdir(parents=True, exist_ok=True)
    variants = [("final", True)] if cfg["model"] == "regress" else [("argmax", False), ("final", True)]
    for name, sp in variants:
        pred = predict(model, cache, cfg, dev, subpixel=sp)
        res[name] = score(pred, cache).to_dict()
        res[name + "_tip_swap_invariant"] = score(tip_swap_invariant(pred, cache), cache).to_dict()
        if sp:
            np.save(a.out / f"pred_{a.split_name}.npy", pred)
    (a.out / f"metrics_{a.split_name}.json").write_text(json.dumps(res, indent=1))
    head = res["final"]
    print(
        f"{a.ckpt.parent.name} {a.split_name}: n={head['n_annotated']} mean={head['mean_err_px']:.2f}px "
        f"median={head['median_err_px']:.2f}px pck={head['pck']}"
    )


if __name__ == "__main__":
    main()
