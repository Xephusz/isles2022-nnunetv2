#!/usr/bin/env bash
# Train folds 0-4 one after another (default trainer: $NNUNET_TRAINER from env.sh = 150 epochs per fold).
#
# You may stop it at any time (Ctrl+C / shutdown / Colab disconnect). Start it again and it continues:
#   - finished folds (training AND validation predictions done) are skipped
#   - a fold that was interrupted is resumed from its last checkpoint_latest (saved every 5 epochs)
#   - a fold whose training finished but whose validation was interrupted only re-runs the validation
#
#   ./03b_train_all_folds.sh                                   # trainer from env.sh
#   ./03b_train_all_folds.sh nnUNetTrainer_250epochs_save5     # another trainer
set -uo pipefail
cd "$(dirname "$0")"
source ./env.sh
echo ">>> Active nnU-Net dataset: $DATASET_ID  $DATASET_NAME"

TRAINER="${1:-$NNUNET_TRAINER}"
shift || true
OUT="$nnUNet_results/$DATASET_NAME/${TRAINER}__nnUNetPlans__3d_fullres"
echo ">>> Trainer: $TRAINER   results: $OUT"

# checkpoint file names differ between nnU-Net versions (.pth in older ones, .safetensors in newer ones)
has() { compgen -G "$1" > /dev/null; }

for FOLD in 0 1 2 3 4; do
  D="$OUT/fold_$FOLD"
  if has "$D/checkpoint_final.*" && [[ -f "$D/validation/summary.json" ]]; then
    echo "=== fold $FOLD already finished, skipping"; continue
  fi
  if has "$D/checkpoint_final.*"; then
    echo "=== fold $FOLD: training done, running the missing validation"
    FOLD=$FOLD ./03_train.sh "$TRAINER" --val "$@" || { echo "validation of fold $FOLD failed - re-run this script"; exit 1; }
    continue
  fi
  RESUME=()
  has "$D/checkpoint_latest.*" && RESUME=(--c)
  echo "=== training fold $FOLD (${RESUME[*]:-from scratch})"
  FOLD=$FOLD ./03_train.sh "$TRAINER" "${RESUME[@]}" "$@" || { echo "fold $FOLD failed - re-run this script to resume"; exit 1; }
done
echo "All 5 folds finished."
