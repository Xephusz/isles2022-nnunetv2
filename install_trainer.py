#!/usr/bin/env python3
"""Copy nnUNetTrainer_save5.py into the installed nnunetv2 package so nnU-Net can find the trainers.
Run this inside the `nnunet` conda env."""
import shutil
from pathlib import Path

import nnunetv2

src = Path(__file__).with_name("nnUNetTrainer_save5.py")
dst_dir = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer" / "variants" / "training_length"
dst_dir.mkdir(parents=True, exist_ok=True)
dst = dst_dir / src.name
shutil.copy(src, dst)
print(f"Installed {dst}")
print("Trainers available: nnUNetTrainer_<N>epochs_save5 for N in 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000")
