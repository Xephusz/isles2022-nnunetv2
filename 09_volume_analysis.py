#!/usr/bin/env python3
"""
Performance by lesion volume (small / medium / large), from the metrics.csv written by 05_evaluate.py.
Default bins: < 5 mL, 5-20 mL, >= 20 mL of GROUND-TRUTH volume (change them with --edges).

Usage:
  python 09_volume_analysis.py --metrics predictions/<run>/metrics.csv
  python 09_volume_analysis.py --metrics predictions/<run>/metrics.csv --edges 4 24   # other bin edges
Outputs: a table in the terminal, volume_bins.csv next to metrics.csv,
         figures/fig3_volume_bins.png
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def tr(x, nd=3):
    return f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True, type=Path)
    ap.add_argument("--edges", type=float, nargs="+", default=[5, 20], help="bin edges in mL (default: 5 20)")
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--fig", type=Path, default=Path("figures/fig3_volume_bins.png"))
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.metrics)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    gt_vol = col("gt_vol_ml")
    M = {k: col(k) for k in ("dice", "precision", "recall", "lesion_f1", "avd_ml", "ald")}

    e = sorted(args.edges)
    labels = [f"< {e[0]:g} mL"] + [f"{a:g}-{b:g} mL" for a, b in zip(e[:-1], e[1:])] + [f">= {e[-1]:g} mL"]
    idx = np.digitize(gt_vol, e)  # 0: < e0 | 1: e0..e1 | ... | last: >= e_last

    out_rows = []
    groups = [(lab, idx == i) for i, lab in enumerate(labels)] + [("All", np.ones(len(rows), bool))]
    for lab, mask in groups:
        n = int(mask.sum())
        if n == 0:
            out_rows.append(dict(bin=lab, n=0)); continue
        d = dict(bin=lab, n=n,
                 dice_mean=M["dice"][mask].mean(), dice_median=np.median(M["dice"][mask]),
                 precision_mean=M["precision"][mask].mean(), recall_mean=M["recall"][mask].mean(),
                 lesion_f1_mean=M["lesion_f1"][mask].mean(),
                 avd_ml_mean=M["avd_ml"][mask].mean(), avd_ml_median=np.median(M["avd_ml"][mask]),
                 ald_mean=M["ald"][mask].mean(),
                 dice_zero=int((M["dice"][mask] == 0).sum()))
        out_rows.append(d)

    # ---- print table ----
    print(f"\n{'Lesion volume':<14}{'n':>6}{'Dice':>8}{'Dice med.':>11}{'Precision':>11}{'Recall':>8}"
          f"{'Lesion F1':>11}{'Vol. diff mean/med':>24}{'Dice=0':>8}")
    for d in out_rows:
        if d["n"] == 0:
            print(f"{d['bin']:<14}{0:>6}   (no patients in this bin)"); continue
        print(f"{d['bin']:<14}{d['n']:>6}{tr(d['dice_mean']):>8}{tr(d['dice_median']):>11}{tr(d['precision_mean']):>11}"
              f"{tr(d['recall_mean']):>8}{tr(d['lesion_f1_mean']):>11}"
              f"{tr(d['avd_ml_mean'], 2) + ' / ' + tr(d['avd_ml_median'], 2):>24}{d['dice_zero']:>8}")
    small = [d["bin"] for d in out_rows[:-1] if 0 < d["n"] < 5]
    if small:
        print(f"\nWARNING: fewer than 5 patients in {', '.join(small)}; the averages of those rows are unreliable.")

    try:  # rank correlation between lesion size and Dice
        from scipy.stats import spearmanr
        rho, p = spearmanr(gt_vol, M["dice"])
        print(f"\nSpearman correlation (reference volume vs. Dice): rho = {tr(rho)}, p = {tr(p, 4)}")
    except Exception:
        pass

    # ---- csv ----
    out_csv = args.out_csv or args.metrics.with_name("volume_bins.csv")
    keys = ["bin", "n", "dice_mean", "dice_median", "precision_mean", "recall_mean", "lesion_f1_mean",
            "avd_ml_mean", "avd_ml_median", "ald_mean", "dice_zero"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(out_rows)
    print(f"Table saved: {out_csv}")

    # ---- figure ----
    if not args.no_fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
        rng = np.random.default_rng(0)
        for a, key, title in ((ax[0], "dice", "Dice"), (ax[1], "lesion_f1", "Lesion F1")):
            data = [M[key][idx == i] for i in range(len(labels))]
            a.boxplot([x if len(x) else [np.nan] for x in data], widths=.5, showfliers=False)
            for i, x in enumerate(data, start=1):
                a.scatter(i + rng.uniform(-.12, .12, len(x)), x, s=22, alpha=.7, zorder=3)
            a.set_xticks(range(1, len(labels) + 1))
            a.set_xticklabels([f"{l}\n(n = {len(x)})" for l, x in zip(labels, data)])
            a.set_title(f"{title} by lesion volume"); a.set_ylim(0, 1.05); a.grid(axis="y", alpha=.3)
        ax[0].set_ylabel("Per-patient score")
        fig.tight_layout()
        args.fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.fig, dpi=200)
        print(f"Figure saved: {args.fig}")


if __name__ == "__main__":
    main()
