#!/usr/bin/env bash
# Source this file (it is sourced automatically by the other .sh scripts).
# Edit NNUNET_BASE to wherever you want the (large) nnU-Net data to live.

export NNUNET_BASE="${NNUNET_BASE:-$HOME/nnunet_data}"
export nnUNet_raw="$NNUNET_BASE/nnUNet_raw"
export nnUNet_preprocessed="$NNUNET_BASE/nnUNet_preprocessed"
export nnUNet_results="${NNUNET_RESULTS:-$NNUNET_BASE/nnUNet_results}"   # set NNUNET_RESULTS to keep results elsewhere (Colab: Google Drive)
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

# Default trainer for training / prediction / summary. Change the epochs HERE (or export NNUNET_TRAINER before sourcing).
#   nnUNetTrainer_<N>epochs_save5   (N = 50 100 150 200 250 300 400 500 750 1000; checkpoint every 5 epochs)
export NNUNET_TRAINER="${NNUNET_TRAINER:-nnUNetTrainer_150epochs_save5}"

# Number of CPU processes used for data augmentation during training.
# Default is high; 6-8 is usually plenty. Lower it if RAM or the CPU is the bottleneck.
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-8}"

# Dataset settings used by all scripts
# Override for the cross-validation experiment, e.g.:
#   DATASET_ID=502 DATASET_NAME=Dataset502_ISLES2022_CV source env.sh
export DATASET_ID="${DATASET_ID:-501}"
export DATASET_NAME="${DATASET_NAME:-Dataset501_ISLES2022}"

# Uncomment if torch.compile causes problems or slow start-up:
# export nnUNet_compile=f
