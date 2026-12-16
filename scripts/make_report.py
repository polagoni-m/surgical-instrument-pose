"""Build the results tables (markdown) and plots from results/*.json.

    python scripts/make_report.py --results results
Writes results/summary.md, results/plots/*.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUNS = [
    ("regress", "B0 direct regression (ResNet-18 + FC)"),
    ("deconv", "B1 heatmap, deconv head (SimpleBaseline-style)"),
    ("deconv_limbs", "B1 + limb orientation field"),
    ("fpn", "Ours w/o limb field (FPN fusion)"),
    ("fpn_limbs", "Ours (FPN fusion + limb field)"),
]
THR = ("5", "10", "20", "40")


def fmt(v, p=1):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{p}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    a = ap.parse_args()
    R = a.results
    lines = ["## Test split (held-out sequences)", ""]
    lines.append("| Model | decode | mean err (px) | median (px) | " + " | ".join(f"PCK@{t}px" for t in THR) + " |")
    lines.append("|---|---|---|---|" + "---|" * len(THR))
    found = {}
    for key, label in RUNS:
        p = R / key / "metrics_test.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        found[key] = m
        for dec in ("argmax", "final"):
            if dec not in m:
                continue
            r = m[dec]
            name = {"argmax": "argmax", "final": "sub-pixel" if key != "regress" else "regression"}[dec]
            lines.append(
                f"| {label} | {name} | {fmt(r['mean_err_px'], 2)} | {fmt(r['median_err_px'], 2)} | "
                + " | ".join(fmt(100 * r["pck"][t]) for t in THR)
                + " |"
            )
    lines += ["", "PCK values are percentages of annotated keypoints within the threshold (1400x986 frame pixels).", ""]

    if "fpn_limbs" in found:
        best = found["fpn_limbs"]["final"]
        lines += [
            "## Per-keypoint (ours, test split)",
            "",
            "| keypoint | n | mean err (px) | PCK@10 | PCK@20 |",
            "|---|---|---|---|---|",
        ]
        for k in best["per_keypoint"]:
            lines.append(
                f"| {k['name']} | {k['n']} | {fmt(k['mean_err_px'], 2)} | {fmt(100 * k['pck@10'])} | {fmt(100 * k['pck@20'])} |"
            )
        sw = found["fpn_limbs"]["final_tip_swap_invariant"]
        lines += [
            "",
            f"Tip-swap-invariant mean error (tips allowed to swap labels): {fmt(sw['mean_err_px'], 2)} px "
            f"vs {fmt(best['mean_err_px'], 2)} px strict.",
            "",
        ]

    seeds = [("fpn", "FPN, no limb field"), ("fpn_limbs", "FPN + limb field (ours)")]
    if all((R / f"{k}_seed1" / "metrics_test.json").exists() for k, _ in seeds):
        lines += ["## Seed check (test split, sub-pixel decoding)", ""]
        lines += ["| model | seed 0 mean (px) | seed 1 mean (px) | seed 0 PCK@10 | seed 1 PCK@10 |", "|---|---|---|---|---|"]
        for k, label in seeds:
            r0 = json.loads((R / k / "metrics_test.json").read_text())["final"]
            r1 = json.loads((R / f"{k}_seed1" / "metrics_test.json").read_text())["final"]
            lines.append(
                f"| {label} | {fmt(r0['mean_err_px'], 2)} | {fmt(r1['mean_err_px'], 2)} | "
                f"{fmt(100 * r0['pck']['10'])} | {fmt(100 * r1['pck']['10'])} |"
            )
        lines.append("")

    # plots
    pd = R / "plots"
    pd.mkdir(parents=True, exist_ok=True)
    if found:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        thr = np.array([float(t) for t in THR])
        for key, label in RUNS:
            if key in found:
                ax.plot(thr, [100 * found[key]["final"]["pck"][t] for t in THR], marker="o", label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(thr, [str(int(t)) for t in thr])
        ax.set_xlabel("threshold (px, 1400x986 frame)")
        ax.set_ylabel("PCK (%)")
        ax.set_title("Test-split PCK by model")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(pd / "pck_curves.png", dpi=120)
        plt.close(fig)
    if "fpn_limbs" in found:
        per = found["fpn_limbs"]["final"]["per_keypoint"]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.bar([k["name"] for k in per], [k["mean_err_px"] for k in per], color="#4C78A8")
        ax.set_ylabel("mean error (px)")
        ax.set_title("Per-keypoint mean error, ours, test split")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        fig.tight_layout()
        fig.savefig(pd / "per_keypoint.png", dpi=120)
        plt.close(fig)
    for key, _ in RUNS:
        log = Path("runs") / key / "train_log.jsonl"
        if log.exists():
            (R / key).mkdir(parents=True, exist_ok=True)
            (R / key / "train_log.jsonl").write_text(log.read_text())
    curves = {
        k: [json.loads(s) for s in (R / k / "train_log.jsonl").read_text().splitlines()]
        for k, _ in RUNS
        if (R / k / "train_log.jsonl").exists()
    }
    if curves:
        fig, ax = plt.subplots(figsize=(7, 4))
        for key, label in RUNS:
            if key in curves:
                ev = [r for r in curves[key] if "val_mean_err_px" in r]
                ax.plot([r["epoch"] + 1 for r in ev], [r["val_mean_err_px"] for r in ev], marker=".", label=label)
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val mean error (px)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(pd / "val_curves.png", dpi=120)
        plt.close(fig)

    lat = sorted((R / "latency").glob("*.json")) if (R / "latency").exists() else []
    if lat:
        lines += ["## Latency (C++ ONNX Runtime, end-to-end: preprocess + inference + decode)", ""]
        lines.append("| model | EP | threads | batch | p50 (ms) | p95 (ms) | p99 (ms) | mean (ms) | frames/s | infer p50 (ms) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for p in lat:
            j = json.loads(p.read_text())
            ep = j["provider"].replace("ExecutionProvider", "")
            thr = j["threads"] or "default"
            for r in j["results"]:
                lines.append(
                    f"| {j['model']} | {ep} | {thr} | {r['batch']} | "
                    f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['mean_ms']:.2f} | {r['frames_per_s']:.1f} | "
                    f"{r['inference_p50_ms']:.2f} |"
                )
        lines.append("")
    (R / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
