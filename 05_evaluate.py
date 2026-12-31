#!/usr/bin/env python3
"""
Evaluate binary lesion segmentations with the ISLES-2022 style metrics:
  - Dice
  - Lesion-wise F1  (3D connected components, 26-connectivity; a GT lesion is a TP if any
                     predicted voxel overlaps it, a predicted lesion with no GT overlap is a FP,
                     a GT lesion with no overlap is a FN)
  - Precision, Recall, Accuracy (voxel-wise, per patient)
  - Absolute volume difference (ml)
  - Absolute lesion count difference

Examples:
  # held-out test set
  python 05_evaluate.py --pred predictions/nnUNetTrainer_250epochs_test --gt $nnUNet_raw/Dataset501_ISLES2022/labelsTs

  # validation fold (nnU-Net writes these predictions automatically at the end of training)
  python 05_evaluate.py \
      --pred $nnUNet_results/Dataset501_ISLES2022/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/fold_0/validation \
      --gt   $nnUNet_raw/Dataset501_ISLES2022/labelsTr
"""
import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

STRUCT_26 = ndimage.generate_binary_structure(3, 3)


def load_mask(path: Path):
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj) > 0.5
    voxel_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0  # mm^3 -> ml
    return arr, voxel_ml


def compute_metrics(pred: np.ndarray, gt: np.ndarray, voxel_ml: float):
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    dice = 1.0 if denom == 0 else 2.0 * inter / denom

    tp_v = int(inter)
    fp_v = int(pred.sum()) - tp_v
    fn_v = int(gt.sum()) - tp_v
    tn_v = int(pred.size) - tp_v - fp_v - fn_v
    precision = tp_v / (tp_v + fp_v) if (tp_v + fp_v) > 0 else (1.0 if gt.sum() == 0 else 0.0)
    recall = tp_v / (tp_v + fn_v) if (tp_v + fn_v) > 0 else 1.0
    accuracy = (tp_v + tn_v) / pred.size

    gt_lab, n_gt = ndimage.label(gt, structure=STRUCT_26)
    pr_lab, n_pr = ndimage.label(pred, structure=STRUCT_26)
    overlap = np.logical_and(pred, gt)
    tp = len(np.unique(gt_lab[overlap]))          # GT lesions hit by the prediction
    pr_hit = len(np.unique(pr_lab[overlap]))      # predicted lesions that touch GT
    fn = n_gt - tp
    fp = n_pr - pr_hit
    f1_denom = 2 * tp + fp + fn
    f1 = 1.0 if f1_denom == 0 else 2.0 * tp / f1_denom

    avd = abs(int(pred.sum()) - int(gt.sum())) * voxel_ml
    ald = abs(n_pr - n_gt)
    return dict(dice=dice, precision=precision, recall=recall, accuracy=accuracy,
                lesion_f1=f1, avd_ml=avd, ald=ald,
                gt_lesions=n_gt, pred_lesions=n_pr, gt_vol_ml=gt.sum() * voxel_ml,
                pred_vol_ml=pred.sum() * voxel_ml)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, type=Path, help="Folder with predicted <case>.nii.gz")
    ap.add_argument("--gt", required=True, type=Path, help="Folder with ground-truth <case>.nii.gz")
    ap.add_argument("--out", type=Path, default=None, help="CSV output (default: <pred>/metrics.csv)")
    args = ap.parse_args()

    pred_files = sorted(args.pred.glob("*.nii.gz"))
    if not pred_files:
        raise SystemExit(f"No .nii.gz predictions in {args.pred}")

    rows = []
    for pf in pred_files:
        gf = args.gt / pf.name
        if not gf.exists():
            print(f"skip {pf.name}: no ground truth")
            continue
        pred, _ = load_mask(pf)
        gt, voxel_ml = load_mask(gf)
        if pred.shape != gt.shape:
            print(f"skip {pf.name}: shape mismatch {pred.shape} vs {gt.shape}")
            continue
        m = compute_metrics(pred, gt, voxel_ml)
        m["case"] = pf.name.replace(".nii.gz", "")
        rows.append(m)
        print(f"{m['case']}: dice={m['dice']:.3f} f1={m['lesion_f1']:.3f} "
              f"avd={m['avd_ml']:.2f}ml ald={m['ald']}")

    if not rows:
        raise SystemExit("Nothing evaluated.")

    keys = ["case", "dice", "precision", "recall", "accuracy", "lesion_f1", "avd_ml", "ald",
            "gt_lesions", "pred_lesions", "gt_vol_ml", "pred_vol_ml"]
    out = args.out or (args.pred / "metrics.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print(f"\n=== Summary over {len(rows)} cases ===")
    print("(std is population std, ddof=0)")
    for k in ("dice", "precision", "recall", "accuracy", "lesion_f1", "avd_ml", "ald"):
        v = np.array([r[k] for r in rows], dtype=float)
        print(f"{k:10s} mean={v.mean():.4f}  median={np.median(v):.4f}  std={v.std():.4f}")
    print(f"\nPer-case results saved to {out}")


if __name__ == "__main__":
    main()
