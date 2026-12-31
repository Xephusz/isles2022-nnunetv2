#!/usr/bin/env bash
# Use this for the 5-fold experiment. It must be SOURCED, and again in EVERY new terminal:
#     source env_cv.sh
export DATASET_ID=502
export DATASET_NAME=Dataset502_ISLES2022_CV
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
echo ">>> Active nnU-Net dataset: $DATASET_ID  $DATASET_NAME"
