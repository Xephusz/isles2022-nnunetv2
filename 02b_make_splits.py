#!/usr/bin/env python3
"""Write nnU-Net's splits_final.json.
  --splits splits.json : the shared 5-fold CV split (list of 5 {"train","val"} entries)
  (no argument)        : the old single split from split_info.json (fold 0 only)"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--splits", type=Path, default=None)
args = ap.parse_args()

name = os.environ.get("DATASET_NAME", "Dataset501_ISLES2022")
try:
    raw = Path(os.environ["nnUNet_raw"]) / name
    pre = Path(os.environ["nnUNet_preprocessed"]) / name
except KeyError:
    sys.exit("Source env.sh first (nnUNet_raw / nnUNet_preprocessed not set).")
if not pre.exists():
    sys.exit(f"{pre} does not exist - run nnUNetv2_plan_and_preprocess first.")


def nn_id(canonical: str) -> str:  # sub-strokecase0004 -> ISLES_0004 (the id used by 01_convert_dataset.py)
    num = int(re.search(r"(\d+)$", canonical).group(1))
    return "ISLES_%04d" % num


if args.splits:
    sp = json.load(open(args.splits))
    splits = [{"train": [nn_id(i) for i in f["train"]], "val": [nn_id(i) for i in f["val"]]} for f in sp["folds"]]
    # sanity: every id must exist in the preprocessed data
    gt = pre / "gt_segmentations"
    if gt.exists():
        have = {p.name[: -len(".nii.gz")] for p in gt.glob("*.nii.gz")}
        used = {i for s in splits for i in s["train"] + s["val"]}
        if used != have:
            sys.exit(f"splits.json does not match the preprocessed dataset: missing={sorted(used - have)[:5]} "
                     f"unused={sorted(have - used)[:5]}. Did you convert with --splits?")
else:
    with open(raw / "split_info.json") as f:
        info = json.load(f)
    if not info["val"]:
        sys.exit("ERROR: this dataset was converted with --splits (the folds are NOT stored in split_info.json), so the\n"
                 "       5 CV folds must be installed explicitly. Run:\n"
                 "           SPLITS_JSON=splits/splits.json ./02_plan_preprocess.sh\n"
                 "       or, if preprocessing is already done:\n"
                 "           python 02b_make_splits.py --splits splits/splits.json")
    splits = [{"train": info["train"], "val": info["val"]}]

with open(pre / "splits_final.json", "w") as f:
    json.dump(splits, f, indent=2)
for k, s in enumerate(splits):
    print(f"fold {k}: train={len(s['train'])}  val={len(s['val'])}")
print(f"Wrote {pre / 'splits_final.json'}")
