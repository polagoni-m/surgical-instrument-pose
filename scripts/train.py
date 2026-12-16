"""Train one configuration and evaluate the best-on-val checkpoint on the test split.

python scripts/train.py --config configs/fpn_limbs.json --cache ~/data/surgpose/cache --out runs/fpn_limbs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sipose.data import PoseDataset, SurgPoseCache, load_split  # noqa: E402
from sipose.evaluation import predict, score  # noqa: E402
from sipose.model import build_model  # noqa: E402
from sipose.preprocess import IN_H, IN_W  # noqa: E402
from sipose.skeleton import NUM_KPTS, NUM_LIMBS  # noqa: E402


def losses(cfg, out, batch, dev):
    valid = batch["valid"].to(dev)
    if cfg["model"] == "regress":
        tgt = (batch["coords_in"].to(dev) + 0.5) / torch.tensor([IN_W, IN_H], device=dev)
        l1 = (out["coords"].float() - tgt).abs().sum(-1)
        loss = (l1 * valid).sum() / valid.sum().clamp(min=1)
        return loss, {"coord": loss.item()}
    hm_loss = F.mse_loss(out["heatmaps"].float(), batch["heatmaps"].to(dev)) * cfg.get("hm_scale", 1000.0)
    logs = {"hm": hm_loss.item()}
    loss = hm_loss
    if "limbs" in out:
        m = batch["limb_mask"].to(dev).repeat_interleave(2, dim=1)
        sq = (out["limbs"].float() - batch["limbs"].to(dev)) ** 2
        limb_loss = (sq * m).sum() / m.sum().clamp(min=1) * cfg.get("hm_scale", 1000.0) * cfg["limb_weight"] * 0.2
        loss = loss + limb_loss
        logs["limb"] = limb_loss.item()
    return loss, logs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("configs/split.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    split = load_split(a.split)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_cache = SurgPoseCache(a.cache, split["train"])
    va_cache = SurgPoseCache(a.cache, split["val"])
    with_limbs = cfg.get("limb_weight", 0.0) > 0
    tr = PoseDataset(tr_cache, train=True, sigma=cfg.get("sigma", 2.0), with_limbs=with_limbs, seed=cfg.get("seed", 0))
    dl = DataLoader(
        tr,
        batch_size=cfg["batch"],
        shuffle=True,
        num_workers=a.workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(cfg.get("seed", 0)),
    )
    model = build_model(cfg, NUM_KPTS, NUM_LIMBS).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    steps = cfg["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    log = open(a.out / "train_log.jsonl", "w")
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"config={a.config.name} train={len(tr)} val={len(va_cache)} params={n_params:.2f}M", flush=True)
    best = float("inf")
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        tr.epoch = ep
        model.train()
        agg: dict[str, float] = {}
        for batch in dl:
            x = batch["image"].to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out = model(x)
            loss, logs = losses(cfg, out, batch, dev)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v / len(dl)
        rec = {"epoch": ep, **agg, "time_s": round(time.time() - t0, 1)}
        if (ep + 1) % cfg.get("eval_every", 2) == 0 or ep == cfg["epochs"] - 1:
            pred = predict(model, va_cache, cfg, dev)
            rep = score(pred, va_cache)
            rec.update({"val_mean_err_px": rep.mean_err, "val_pck@10": rep.pck[10.0]})
            if rep.mean_err < best:
                best = rep.mean_err
                torch.save({"cfg": cfg, "state": model.state_dict(), "epoch": ep}, a.out / "best.pt")
        if dev.type == "cuda":
            rec["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    print(f"done best_val_mean_err_px={best:.3f} wall_s={time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
