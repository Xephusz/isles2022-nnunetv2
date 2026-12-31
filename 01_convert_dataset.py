#!/usr/bin/env python3
"""
Convert the BIDS-style ISLES-2022 release into nnU-Net v2 raw format (3D, DWI + ADC).

Expected input: the folder that directly contains the sub-strokecaseXXXX folders and "derivatives", e.g.
  ISLES-2022/
    sub-strokecase0001/ses-0001/dwi/..._dwi.nii.gz
    sub-strokecase0001/ses-0001/adc/..._adc.nii.gz
    derivatives/sub-strokecase0001/ses-0001/..._msk.nii.gz
(files are located by the keywords "dwi", "adc" and "msk" in their names, searched recursively, so small
differences in the folder layout do not matter).

Output, in $nnUNet_raw/$DATASET_NAME:
  imagesTr / labelsTr : the training pool (channel 0 = DWI, channel 1 = ADC; binary lesion mask)
  imagesTs / labelsTs : held-out test cases (labelsTs is only used for evaluation)
  dataset.json, split_info.json

Two modes
  --splits splits/splits.json   (recommended) test set = "test" list of the shared split; everything else goes to
                                imagesTr and the 5 CV folds are installed later by 02b_make_splits.py
  (no --splits)                 quick single split: random 200 train / 25 val / 25 test (--n-val, --n-test, --seed)

Usage:
  python 01_convert_dataset.py --isles-root /path/to/ISLES-2022 --splits splits/splits.json
"""
import argparse
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

DEFAULT_NAME = "Dataset501_ISLES2022"


def _nifti_files(folder: Path):
    """All NIfTI files under folder (recursive), sorted."""
    if not folder.exists():
        return []
    return sorted(f for f in folder.rglob("*") if f.is_file() and f.name.lower().endswith((".nii", ".nii.gz")))


def _pick(files, include, exclude=()):
    """First file whose lower-case name contains any `include` keyword and none of `exclude`."""
    for f in files:
        n = f.name.lower()
        if any(k in n for k in include) and not any(k in n for k in exclude):
            return f
    return None


def find_case_files(root: Path, sub: Path):
    """Return (dwi, adc, mask) paths for one subject (None where missing).

    Searches recursively and matches on keywords in the file name, so it does not depend
    on the exact folder layout (e.g. ses-0001/dwi/ vs. files directly in ses-0001/).
    """
    imgs = _nifti_files(sub)
    dwi = _pick(imgs, ["dwi"], exclude=["adc"])
    adc = _pick(imgs, ["adc"])
    mask = _pick(_nifti_files(root / "derivatives" / sub.name), ["msk", "mask", "lesion"])
    return dwi, adc, mask


def align_to(ref: sitk.Image, img: sitk.Image, interpolator) -> sitk.Image:
    """Make img live on exactly the same grid as ref (nnU-Net requires this across channels/labels)."""
    same = (
        img.GetSize() == ref.GetSize()
        and np.allclose(img.GetSpacing(), ref.GetSpacing(), atol=1e-3)
        and np.allclose(img.GetOrigin(), ref.GetOrigin(), atol=1e-2)
        and np.allclose(img.GetDirection(), ref.GetDirection(), atol=1e-3)
    )
    if same:
        img.CopyInformation(ref)  # remove tiny floating point header differences
        return img
    print("    note: grid mismatch, resampling onto the DWI grid")
    return sitk.Resample(img, ref, sitk.Transform(), interpolator, 0, img.GetPixelID())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--isles-root", required=True, type=Path, help="Folder containing sub-strokecase*/ and derivatives/")
    ap.add_argument("--nnunet-raw", type=Path, default=None, help="Defaults to $nnUNet_raw")
    ap.add_argument("--dataset-name", default=os.environ.get("DATASET_NAME", DEFAULT_NAME))
    ap.add_argument("--splits", type=Path, default=None,
                    help="shared splits.json from 10_make_splits.py: its test set goes to imagesTs, "
                         "everything else to imagesTr (the 5 CV folds are installed later by 02b_make_splits.py)")
    ap.add_argument("--force", action="store_true",
                    help="delete an existing conversion in the target dataset folder and start clean")
    ap.add_argument("--n-val", type=int, default=25)
    ap.add_argument("--n-test", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = args.nnunet_raw or (Path(os.environ["nnUNet_raw"]) if "nnUNet_raw" in os.environ else None)
    if raw is None:
        sys.exit("Set $nnUNet_raw (source env.sh) or pass --nnunet-raw")
    out = raw / args.dataset_name
    print(f"Target dataset folder: {out}")
    existing = [d for d in ("imagesTr", "labelsTr", "imagesTs", "labelsTs") if (out / d).exists() and any((out / d).iterdir())]
    if existing:
        if not args.force:
            sys.exit(f"\nERROR: {out} already contains a conversion ({', '.join(existing)}).\n"
                     "Writing into it would MIX two different splits. Either\n"
                     "  - use a different dataset, e.g.  export DATASET_ID=502 DATASET_NAME=Dataset502_ISLES2022_CV; source env.sh\n"
                     "    (or simply: source env_cv.sh), or\n"
                     "  - re-run with --force to delete the existing conversion first.")
        print("--force: removing the existing conversion")
        for d in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
            shutil.rmtree(out / d, ignore_errors=True)
        for fn in ("dataset.json", "split_info.json"):
            if (out / fn).exists():
                (out / fn).unlink()
    for d in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # ---- discover cases -------------------------------------------------
    cases = []
    shown_listing = False
    for sub in sorted(args.isles_root.glob("sub-strokecase*")):
        dwi, adc, mask = find_case_files(args.isles_root, sub)
        if not (dwi and adc and mask):
            print(f"WARNING: skipping {sub.name} (dwi={bool(dwi)}, adc={bool(adc)}, mask={bool(mask)})")
            if not shown_listing:
                shown_listing = True
                print(f"  Files found for {sub.name}:")
                for f in sorted(sub.rglob("*")):
                    print("   ", f.relative_to(args.isles_root))
                for f in sorted((args.isles_root / "derivatives" / sub.name).rglob("*")):
                    print("   ", f.relative_to(args.isles_root))
            continue
        m = re.search(r"(\d+)$", sub.name)
        case_id = f"ISLES_{int(m.group(1)):04d}" if m else f"ISLES_{len(cases):04d}"
        cases.append((case_id, dwi, adc, mask, sub.name))
    if not cases:
        sys.exit(f"No complete cases found under {args.isles_root}")
    print(f"Found {len(cases)} complete cases")

    # ---- random split ---------------------------------------------------
    ids = [c[0] for c in cases]
    if args.splits:
        sp = json.load(open(args.splits))
        test_canon = set(sp["test"])
        have = {c[4] for c in cases}
        if test_canon - have or have - set(sp["volumes_ml"]):
            sys.exit("Patients on disk do not match splits.json: "
                     f"missing={sorted(test_canon - have)[:5]} extra={sorted(have - set(sp['volumes_ml']))[:5]}")
        test_ids = sorted(c[0] for c in cases if c[4] in test_canon)
        train_ids = sorted(c[0] for c in cases if c[4] not in test_canon)  # CV pool; folds come from splits.json
        val_ids = []
    else:
        rng = random.Random(args.seed)
        shuffled = ids[:]
        rng.shuffle(shuffled)
        test_ids = sorted(shuffled[: args.n_test])
        val_ids = sorted(shuffled[args.n_test : args.n_test + args.n_val])
        train_ids = sorted(shuffled[args.n_test + args.n_val :])
    print(f"Split: {len(train_ids)} train / {len(val_ids)} val / {len(test_ids)} test (seed={args.seed})")
    test_set = set(test_ids)

    # ---- convert --------------------------------------------------------
    for i, (cid, dwi_p, adc_p, msk_p, _sub) in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {cid}")
        dwi = sitk.Cast(sitk.ReadImage(str(dwi_p)), sitk.sitkFloat32)
        adc = sitk.Cast(sitk.ReadImage(str(adc_p)), sitk.sitkFloat32)
        msk = sitk.ReadImage(str(msk_p))
        adc = align_to(dwi, adc, sitk.sitkLinear)
        msk = align_to(dwi, msk, sitk.sitkNearestNeighbor)
        msk = sitk.Cast(msk > 0, sitk.sitkUInt8)  # binary 0/1 label

        img_dir, lbl_dir = ("imagesTs", "labelsTs") if cid in test_set else ("imagesTr", "labelsTr")
        sitk.WriteImage(dwi, str(out / img_dir / f"{cid}_0000.nii.gz"))
        sitk.WriteImage(adc, str(out / img_dir / f"{cid}_0001.nii.gz"))
        sitk.WriteImage(msk, str(out / lbl_dir / f"{cid}.nii.gz"))

    # ---- metadata -------------------------------------------------------
    dataset_json = {
        "channel_names": {"0": "DWI", "1": "ADC"},
        "labels": {"background": 0, "lesion": 1},
        "numTraining": len(train_ids) + len(val_ids),
        "file_ending": ".nii.gz",
    }
    with open(out / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)
    with open(out / "split_info.json", "w") as f:
        json.dump({"seed": args.seed, "train": train_ids, "val": val_ids, "test": test_ids}, f, indent=2)
    print(f"\nDone. Dataset written to {out}")


if __name__ == "__main__":
    main()
