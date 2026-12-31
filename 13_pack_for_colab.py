#!/usr/bin/env python3
"""
Pack everything that Google Colab needs into two zip files (run locally, after 01_convert_dataset.py --splits ...):

  colab_pack/isles_nnunet_code.zip            all scripts + splits/splits.json
  colab_pack/<DATASET_NAME>_raw.zip           the converted nnU-Net raw dataset (imagesTr/Ts, labelsTr/Ts, dataset.json)

Upload both zips to ONE folder in your Google Drive (e.g. MyDrive/isles_cv/) and open the Colab notebook.

  source env_cv.sh
  python 13_pack_for_colab.py --splits splits/splits.json
"""
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--splits", type=Path, default=Path("splits/splits.json"))
ap.add_argument("--out", type=Path, default=Path("colab_pack"))
args = ap.parse_args()

here = Path(__file__).resolve().parent
name = os.environ.get("DATASET_NAME")
if not name or "nnUNet_raw" not in os.environ:
    sys.exit("Run  source env_cv.sh  first (DATASET_NAME / nnUNet_raw not set).")
raw = Path(os.environ["nnUNet_raw"])
if not (raw / name / "imagesTr").exists():
    sys.exit(f"{raw / name} not found - run 01_convert_dataset.py --splits ... first.")
if not args.splits.exists():
    sys.exit(f"{args.splits} not found.")
args.out.mkdir(parents=True, exist_ok=True)

# 1) code + splits
with tempfile.TemporaryDirectory() as tmp:
    dst = Path(tmp) / "isles_nnunet"
    shutil.copytree(here, dst, ignore=shutil.ignore_patterns(
        "__pycache__", "predictions", "figures", "colab_pack", "splits", "*.zip", ".venv", ".git", ".idea"))
    (dst / "splits").mkdir(exist_ok=True)
    shutil.copy(args.splits, dst / "splits" / "splits.json")
    z1 = shutil.make_archive(str(args.out / "isles_nnunet_code"), "zip", root_dir=tmp, base_dir="isles_nnunet")

# 2) raw dataset (zip root = dataset folder, so it unpacks straight into nnUNet_raw/)
z2 = shutil.make_archive(str(args.out / f"{name}_raw"), "zip", root_dir=str(raw), base_dir=name)

for z in (z1, z2):
    print(f"{z}  ({Path(z).stat().st_size / 1e6:.1f} MB)")
print("\nUpload both zip files to one Google Drive folder (e.g. MyDrive/isles_cv/).")
