#!/usr/bin/env python3
"""
Training curves: loss (left) and validation pseudo-Dice (right), parsed from the nnU-Net training logs
(works across crashes / resumes: later logs win). The loss is negative because nnU-Net minimises
-Dice + cross-entropy; values closer to -1 are better.

Usage:
  python 06_plot_training_curves.py
  python 06_plot_training_curves.py --fold-dir "$nnUNet_results/Dataset501_ISLES2022/nnUNetTrainer_250epochs_save5__nnUNetPlans__3d_fullres/fold_0"
Output: figures/fig1_training_curves.png
(for cross-validation run it once per fold with --fold-dir .../fold_k and --out figures/training_fold_k.png)
"""
import argparse
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EPOCH_RE = re.compile(r":\s+Epoch (\d+)\s*$")
TRAIN_RE = re.compile(r"train_loss\s+(-?[\d.]+)")
VAL_RE = re.compile(r"val_loss\s+(-?[\d.]+)")
DICE_RE = re.compile(r"Pseudo dice \[(?:np\.float32\()?(-?[\d.]+|nan)")


def parse_logs(fold_dir: Path):
    data = {}  # epoch -> dict
    for log in sorted(fold_dir.glob("training_log_*.txt")):  # chronological by name
        epoch = None
        for line in log.read_text(errors="ignore").splitlines():
            m = EPOCH_RE.search(line)
            if m:
                epoch = int(m.group(1)); data[epoch] = {}; continue   # later logs overwrite earlier ones
            if epoch is None:
                continue
            for key, rx in (("train", TRAIN_RE), ("val", VAL_RE), ("dice", DICE_RE)):
                m = rx.search(line)
                if m:
                    data[epoch][key] = float(m.group(1))
    epochs = sorted(e for e, v in data.items() if {"train", "val", "dice"} <= v.keys())
    if not epochs:
        raise SystemExit(f"No complete epochs found in logs under {fold_dir}")
    arr = lambda k: np.array([data[e][k] for e in epochs])
    return np.array(epochs), arr("train"), arr("val"), arr("dice")


def ema(x, a=0.9):
    out, cur = [], x[0]
    for v in x:
        cur = a * cur + (1 - a) * v
        out.append(cur)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("figures/fig1_training_curves.png"))
    args = ap.parse_args()

    fold_dir = args.fold_dir
    if fold_dir is None:
        base = Path(os.environ["nnUNet_results"]) / os.environ.get("DATASET_NAME", "Dataset501_ISLES2022")
        cands = sorted(base.glob("*__nnUNetPlans__3d_fullres/fold_0"), key=lambda p: p.stat().st_mtime)
        if not cands:
            raise SystemExit(f"No trained model found under {base}; pass --fold-dir")
        fold_dir = cands[-1]
    print("Reading logs from", fold_dir)

    ep, tr, va, dc = parse_logs(fold_dir)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))

    ax[0].plot(ep, tr, label="Training loss", lw=1.6)
    ax[0].plot(ep, va, label="Validation loss", lw=1.6)
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss (Dice + CE)")
    ax[0].set_title("Training and validation loss"); ax[0].grid(alpha=.3); ax[0].legend()

    ax[1].plot(ep, dc, color="tab:green", alpha=.35, lw=1.2, label="Pseudo-Dice")
    ax[1].plot(ep, ema(dc), color="tab:green", lw=2, label="Pseudo-Dice (EMA)")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Pseudo-Dice")
    ax[1].set_title("Validation pseudo-Dice"); ax[1].set_ylim(0, 1); ax[1].grid(alpha=.3); ax[1].legend(loc="lower right")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"Saved {args.out}  ({len(ep)} epochs)")


if __name__ == "__main__":
    main()
