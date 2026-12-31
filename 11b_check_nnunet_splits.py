#!/usr/bin/env python3
"""
nnU-Net only: verify that nnU-Net's splits_final.json and imagesTs match the shared splits.json.

  source env_cv.sh
  python 11b_check_nnunet_splits.py --splits splits/splits.json
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

failures = []


def ok(condition, message):
    print(("  [ OK ]  " if condition else "  [FAIL]  ") + message)
    if not condition:
        failures.append(message)
    return condition


def canonical(x):
    num = int(re.search(r"(\d+)$", str(x)).group(1))
    return "sub-strokecase%04d" % num


ap = argparse.ArgumentParser()
ap.add_argument("--splits", required=True, type=Path)
args = ap.parse_args()
sp = json.load(open(args.splits, encoding="utf-8-sig"))

name = os.environ.get("DATASET_NAME")
if not name or "nnUNet_preprocessed" not in os.environ or "nnUNet_raw" not in os.environ:
    sys.exit("Environment not set. Run first:  source env_cv.sh")

print(f"nnU-Net dataset: {name}")
sf = Path(os.environ["nnUNet_preprocessed"]) / name / "splits_final.json"
if ok(sf.exists(), f"{sf} exists"):
    s = json.load(open(sf))
    ok(len(s) == len(sp["folds"]), f"splits_final.json contains {len(s)} fold(s) (expected {len(sp['folds'])})")
    for k, (a, b) in enumerate(zip(s, sp["folds"])):
        same = (sorted(canonical(i) for i in a["val"]) == sorted(b["val"])
                and sorted(canonical(i) for i in a["train"]) == sorted(b["train"]))
        ok(same, f"fold {k}: splits_final.json == splits.json")

ts = Path(os.environ["nnUNet_raw"]) / name / "imagesTs"
if ok(ts.exists(), f"{ts} exists"):
    ids = sorted({canonical(re.sub(r"_\d{4}\.nii(\.gz)?$", "", p.name)) for p in ts.iterdir()})
    ok(ids == sorted(sp["test"]), f"imagesTs contains exactly the {len(sp['test'])} test patients")

print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED"))
sys.exit(1 if failures else 0)
