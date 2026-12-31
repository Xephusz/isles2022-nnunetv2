#!/usr/bin/env bash
# Train fold 0 of the 3D full-res nnU-Net.
#
# Usage:
#   ./03_train.sh                                # trainer from env.sh ($NNUNET_TRAINER, default 150 epochs, checkpoint every 5)
#   FOLD=3 ./03_train.sh                         # another fold
#   ./03_train.sh "$NNUNET_TRAINER" --c          # resume an interrupted run (trainer name first, then nnU-Net options)
#
# Trainer names: nnUNetTrainer_<N>epochs_save5 (N = 50 100 150 200 250 300 400 500 750 1000), after  python install_trainer.py
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
echo ">>> Active nnU-Net dataset: $DATASET_ID  $DATASET_NAME"

TRAINER="${1:-$NNUNET_TRAINER}"
shift || true

# --- make sure nnU-Net can find the trainer; install / refresh our custom trainers automatically if not ---
trainer_ok() {
python - "$TRAINER" > /dev/null 2>&1 <<'PY'
import sys
from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name
recursive_find_trainer_class_by_name(sys.argv[1])
PY
}
if ! trainer_ok; then
  echo ">>> Trainer $TRAINER not found in nnU-Net - (re)installing the custom trainers (install_trainer.py)"
  python install_trainer.py || { echo "install_trainer.py failed - is the nnunet conda env active?"; exit 1; }
  if ! trainer_ok; then
    echo "ERROR: $TRAINER is still unknown. The project copy of nnUNetTrainer_save5.py is probably outdated"
    echo "       (allowed names: nnUNetTrainer_<N>epochs_save5, N = 50 100 150 200 250 300 400 500 750 1000)."
    exit 1
  fi
fi

FOLD="${FOLD:-0}"   # e.g.  FOLD=3 ./03_train.sh

# --- sanity check of the installed split: the requested fold must exist and have validation cases ---
python - "$FOLD" <<'PY' || exit 1
import json, os, sys
fold = int(sys.argv[1])
p = os.path.join(os.environ["nnUNet_preprocessed"], os.environ["DATASET_NAME"], "splits_final.json")
if not os.path.exists(p):
    sys.exit(0)  # nnU-Net will create its own random split
s = json.load(open(p))
fix = "Fix:  python 02b_make_splits.py --splits splits/splits.json   (then: python 11b_check_nnunet_splits.py --splits splits/splits.json)"
if fold >= len(s):
    sys.exit(f"ERROR: splits_final.json has only {len(s)} fold(s) but fold {fold} was requested.\n{fix}")
if not s[fold]["val"]:
    sys.exit(f"ERROR: fold {fold} in splits_final.json has NO validation cases ({len(s[fold]['train'])} train) - wrong split installed.\n{fix}")
print(f">>> fold {fold}: {len(s[fold]['train'])} train / {len(s[fold]['val'])} validation cases (splits_final.json has {len(s)} fold(s))")
PY
nnUNetv2_train "$DATASET_ID" 3d_fullres "$FOLD" -tr "$TRAINER" -device cuda "$@"
