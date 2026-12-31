#!/usr/bin/env python3
"""
Predicted vs. reference lesion volume (left) and per-patient Dice / lesion-F1
distribution (right), from the metrics.csv written by 05_evaluate.py.

Usage:
  python 07_plot_results.py --metrics predictions/epoch50_test/metrics.csv
Output: figures/fig2_results.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/fig2_results.png"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.metrics)))
    gt = np.array([float(r["gt_vol_ml"]) for r in rows])
    pr = np.array([float(r["pred_vol_ml"]) for r in rows])
    dice = np.array([float(r["dice"]) for r in rows])
    f1 = np.array([float(r["lesion_f1"]) for r in rows])

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))

    lim = max(gt.max(), pr.max()) * 1.05
    ax[0].scatter(gt, pr, s=28, alpha=.8)
    ax[0].plot([0, lim], [0, lim], "k--", lw=1, label="Equal volume")
    ax[0].set_xlim(0, lim); ax[0].set_ylim(0, lim)
    ax[0].set_xlabel("Reference lesion volume (mL)"); ax[0].set_ylabel("Predicted lesion volume (mL)")
    r = np.corrcoef(gt, pr)[0, 1] if len(gt) > 2 else float("nan")
    ax[0].set_title(f"Predicted vs. reference volume (r = {r:.3f})")
    ax[0].grid(alpha=.3); ax[0].legend(loc="upper left")

    ax[1].boxplot([dice, f1], widths=.5, showfliers=False)
    rng = np.random.default_rng(0)
    for i, v in enumerate([dice, f1], start=1):
        ax[1].scatter(i + rng.uniform(-.12, .12, len(v)), v, s=22, alpha=.7, zorder=3)
    ax[1].set_xticks([1, 2]); ax[1].set_xticklabels(["Dice", "Lesion F1"])
    ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("Per-patient score")
    ax[1].set_title(f"Per-patient distribution (n = {len(dice)})"); ax[1].grid(axis="y", alpha=.3)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
