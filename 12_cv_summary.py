#!/usr/bin/env python3
"""
Summarise a 5-fold cross-validation + ensemble experiment (uses the metric code of 05_evaluate.py).

 1. Cross-validation: nnU-Net writes the validation predictions of every fold at the end of training
    ($nnUNet_results/<dataset>/<trainer>__nnUNetPlans__3d_fullres/fold_k/validation). They are evaluated
    against labelsTr -> one row per fold, then mean +- std over the 5 folds.
 2. Test set (optional): any number of prediction folders (e.g. the 5-fold ensemble and/or single-fold models)
    evaluated against labelsTs -> patient-level mean +- std and median.

Usage:
  python 12_cv_summary.py --trainer nnUNetTrainer_150epochs_save5 \
      --test-pred ensemble=predictions/nnUNetTrainer_150epochs_save5_f01234_test \
      --test-pred fold0=predictions/nnUNetTrainer_150epochs_save5_f0_test
Output: cv_summary.csv + tables in the terminal.
"""
import argparse
import csv
import importlib.util
import os
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("evalmod", Path(__file__).with_name("05_evaluate.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

KEYS = ["dice", "precision", "recall", "accuracy", "lesion_f1", "avd_ml", "ald"]
HEAD = ["Dice", "Precision", "Recall", "Accuracy", "Lesion F1", "Volume diff (mL)", "Lesion count diff"]


def tr(x, nd=3):
    return f"{x:.{nd}f}"


def eval_dir(pred_dir: Path, gt_dir: Path):
    out = []
    for pf in sorted(pred_dir.glob("*.nii.gz")):
        gf = gt_dir / pf.name
        if not gf.exists():
            continue
        pred, _ = ev.load_mask(pf)
        gt, vox = ev.load_mask(gf)
        if pred.shape != gt.shape:
            continue
        out.append(ev.compute_metrics(pred, gt, vox))
    if not out:
        raise SystemExit(f"nothing evaluated in {pred_dir} (vs {gt_dir})")
    return out


def col(rows, k):
    return np.array([r[k] for r in rows], dtype=float)


def fmt(k, v):
    return tr(v, 2 if k == "avd_ml" else (2 if k == "ald" else 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trainer", default=os.environ.get("NNUNET_TRAINER", "nnUNetTrainer_150epochs_save5"))
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="folder that contains fold_0 ... fold_4 (default: derived from $nnUNet_results)")
    ap.add_argument("--gt-train", type=Path, default=None, help="labelsTr (default: $nnUNet_raw/<dataset>/labelsTr)")
    ap.add_argument("--gt-test", type=Path, default=None, help="labelsTs (default: $nnUNet_raw/<dataset>/labelsTs)")
    ap.add_argument("--test-pred", action="append", default=[], metavar="LABEL=DIR")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("cv_summary.csv"))
    args = ap.parse_args()

    name = os.environ.get("DATASET_NAME", "Dataset501_ISLES2022")
    res = args.results_dir or Path(os.environ["nnUNet_results"]) / name / f"{args.trainer}__nnUNetPlans__3d_fullres"
    gt_tr = args.gt_train or Path(os.environ["nnUNet_raw"]) / name / "labelsTr"
    gt_ts = args.gt_test or Path(os.environ["nnUNet_raw"]) / name / "labelsTs"

    csv_rows = []

    # ---------------- 1. cross-validation ----------------
    print("\n=== Cross-validation (validation folds) ===")
    print(f"{'Fold':<10}{'n':>6}" + "".join(f"{h:>20}" for h in HEAD))
    fold_means = []
    for k in range(args.n_folds):
        d = res / f"fold_{k}" / "validation"
        if not d.exists():
            print(f"fold {k}: {d} not found (training not finished?)"); continue
        rows = eval_dir(d, gt_tr)
        m = {key: col(rows, key).mean() for key in KEYS}
        fold_means.append(m)
        print(f"{'Fold ' + str(k):<10}{len(rows):>6}" + "".join(f"{fmt(key, m[key]):>20}" for key in KEYS))
        csv_rows.append(dict(section="cv_fold", label=f"fold{k}", n=len(rows), **{f"{key}_mean": m[key] for key in KEYS}))
    if fold_means:
        print(f"{'Mean ± std':<10}{'':>6}" + "".join(
            f"{fmt(key, np.mean([m[key] for m in fold_means])) + ' ± ' + fmt(key, np.std([m[key] for m in fold_means])):>20}"
            for key in KEYS))
        csv_rows.append(dict(section="cv_mean_over_folds", label=f"{len(fold_means)} folds",
                             **{f"{key}_mean": np.mean([m[key] for m in fold_means]) for key in KEYS},
                             **{f"{key}_std": np.std([m[key] for m in fold_means]) for key in KEYS}))
        print("(std: across folds, population std / ddof=0)")

    # ---------------- 2. test predictions ----------------
    for spec_ in args.test_pred:
        label, _, path = spec_.partition("=")
        rows = eval_dir(Path(path), gt_ts)
        print(f"\n=== Test set: {label} ({len(rows)} patients, per-patient mean ± std | median) ===")
        line = []
        d = dict(section="test", label=label, n=len(rows))
        for key, h in zip(KEYS, HEAD):
            v = col(rows, key)
            line.append(f"{h}: {fmt(key, v.mean())} ± {fmt(key, v.std())} | {fmt(key, np.median(v))}")
            d[f"{key}_mean"], d[f"{key}_std"], d[f"{key}_median"] = v.mean(), v.std(), np.median(v)
        print("\n".join("  " + l for l in line))
        csv_rows.append(d)

    # ---------------- csv ----------------
    fields = ["section", "label", "n"] + [f"{k}_{s}" for k in KEYS for s in ("mean", "std", "median")]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(csv_rows)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
