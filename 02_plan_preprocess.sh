#!/usr/bin/env bash
# Plans the 3D full-res nnU-Net, preprocesses the data, then installs the train/validation folds.
#   SPLITS_JSON=splits/splits.json ./02_plan_preprocess.sh    -> the shared 5 CV folds (recommended)
#   ./02_plan_preprocess.sh                                   -> single split created by 01_convert_dataset.py (quick mode)
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
echo ">>> Active nnU-Net dataset: $DATASET_ID  $DATASET_NAME"
if [[ -n "${SPLITS_JSON:-}" && "$DATASET_NAME" == "Dataset501_ISLES2022" ]]; then
  echo "ERROR: SPLITS_JSON is set but the active dataset is the single-split one (Dataset501_ISLES2022)."
  echo "Run  source env_cv.sh  in this terminal first (it selects Dataset502_ISLES2022_CV)."
  exit 1
fi

# -np = number of preprocessing processes (lower it if you run out of RAM)
nnUNetv2_plan_and_preprocess -d "$DATASET_ID" -c 3d_fullres --verify_dataset_integrity -np 4

# SPLITS_JSON=splits/splits.json  -> install the shared 5 CV folds; unset -> single split (quick mode)
python 02b_make_splits.py ${SPLITS_JSON:+--splits "$SPLITS_JSON"}

echo
echo "Planned patch size / batch size (nnU-Net's default plan is designed for GPUs with about 8 GB of VRAM):"
python - << 'PY'
import json, os
p = os.path.join(os.environ["nnUNet_preprocessed"], os.environ["DATASET_NAME"], "nnUNetPlans.json")
cfg = json.load(open(p))["configurations"]["3d_fullres"]
print("  patch_size:", cfg["patch_size"], " batch_size:", cfg["batch_size"])
PY
