# 3D nnU-Net for ISLES-2022 stroke lesion segmentation

Reproducible training and evaluation of the official **[nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet)** (`3d_fullres`)
on the **[ISLES-2022](https://doi.org/10.5281/zenodo.7153326)** ischemic stroke dataset (DWI + ADC), working directly on
the **3D volumes** instead of 2D slices.

The repository is a thin, scripted layer around nnU-Net that adds what a fair comparison needs:

- **A fixed, shareable data split**: a held-out test set plus 5 cross-validation folds, stratified by lesion volume, stored
  in a file with a checksum, so everybody who uses it trains and tests on exactly the same patients.
- **5-fold cross-validation and a 5-model ensemble** with one command each.
- **Complete metrics**: Dice, precision, recall, accuracy, lesion-wise F1, absolute volume difference and lesion count difference.
- Resumable training (checkpoint every 5 epochs), analysis by lesion size, plots, and a Google Colab notebook.

> **Research use only.** This code and the models it produces are not medical devices and must not be used for clinical decisions.

## Contents
- [Requirements](#requirements)
- [Installation](#installation)
- [Data](#data)
- [Quick start (5-fold CV)](#quick-start-5-fold-cv)
- [Step by step](#step-by-step)
- [Looking at the results](#looking-at-the-results)
- [Metrics](#metrics)
- [The shared split and reproducibility](#the-shared-split-and-reproducibility)
- [Configuration](#configuration)
- [Stopping and resuming](#stopping-and-resuming)
- [Quick single-split run](#quick-single-split-run)
- [Google Colab](#google-colab)
- [Troubleshooting](#troubleshooting)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## Requirements
- **Linux** (developed on Linux Mint 22 / Ubuntu-based). On Windows use WSL2 for the `.sh` scripts; the split checker
  `11_check_splits.py` is pure Python and also runs natively on Windows.
- **NVIDIA GPU with at least 8 GB VRAM** and a working CUDA driver. nnU-Net's default plan for this dataset
  (patch 80x96x80, batch size 7) fits into 8 GB.
- Python 3.10 - 3.12 (developed with 3.11), conda recommended.
- About 10 GB of free disk space (converted data, preprocessed data, checkpoints of 5 folds).
- Reference speed: about **145 s per epoch** on an RTX 4070 Laptop GPU (8 GB), i.e. roughly 6 hours per fold with 150 epochs
  and 30 hours for all 5 folds. Faster GPUs are proportionally faster as long as the CPU can keep up with data augmentation.

## Installation
```bash
git clone <this-repository-url>
cd <repository-folder>

conda create -n nnunet python=3.11 -y
conda activate nnunet

# 1) PyTorch with the CUDA build that matches your driver: https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2) the remaining dependencies
pip install -r requirements.txt

# 3) register the custom trainers (they save a checkpoint every 5 epochs) inside the installed nnU-Net
python install_trainer.py

chmod +x *.sh
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # should print True and your GPU
```
Run `python install_trainer.py` again whenever you re-create the environment or upgrade `nnunetv2`.

## Data
Download **ISLES-2022** (250 training cases, 1.7 GB) from Zenodo: <https://doi.org/10.5281/zenodo.7153326>, and unzip it.
You need the folder that **directly contains** the `sub-strokecaseXXXX` folders and `derivatives`:

```
ISLES-2022/
  sub-strokecase0001/ses-0001/dwi/..._dwi.nii.gz
  sub-strokecase0001/ses-0001/adc/..._adc.nii.gz
  ...
  derivatives/sub-strokecase0001/ses-0001/..._msk.nii.gz
```
Files are found by the keywords `dwi`, `adc` and `msk` in their names (searched recursively), so small layout differences are
fine. The input channels are **DWI** and **ADC**; FLAIR is not used. A few ISLES-2022 cases contain no lesion (empty mask);
the metrics handle this (see [Metrics](#metrics)).

In the commands below `/data/ISLES-2022` stands for that folder.

## Quick start (5-fold CV)
```bash
source env_cv.sh                                                     # selects the CV dataset + sets nnU-Net paths (in EVERY new terminal)

python 10_make_splits.py --isles-root /data/ISLES-2022               # 1. create the shared split (or use someone's splits.json)
python 11_check_splits.py --splits splits/splits.json --isles-root /data/ISLES-2022

python 01_convert_dataset.py --isles-root /data/ISLES-2022 --splits splits/splits.json   # 2. convert to nnU-Net format
SPLITS_JSON=splits/splits.json ./02_plan_preprocess.sh               # 3. plan, preprocess, install the 5 folds
python 11b_check_nnunet_splits.py --splits splits/splits.json        #    must print ALL CHECKS PASSED

./03b_train_all_folds.sh                                             # 4. train folds 0-4 (resumable)

python 04_predict.py --fold 0 1 2 3 4                                # 5. predict the test set with the 5-fold ensemble
python 12_cv_summary.py --test-pred ensemble=predictions/nnUNetTrainer_150epochs_save5_f01234_test   # 6. results
```

## Step by step

### 1. Create (or obtain) the split
```bash
python 10_make_splits.py --isles-root /data/ISLES-2022          # writes splits/splits.json and splits/splits.csv
```
Defaults: seed 42, 50 test patients, 5 folds on the remaining 200 patients (160 train / 40 validation per fold), stratified by
lesion volume. Options: `--n-test`, `--n-folds`, `--seed`, `--bins`. If you want results that are comparable with somebody
else's, **use their `splits.json` instead of generating a new one** and verify it with
`python 11_check_splits.py --splits splits.json --sha256 <their fingerprint>`. Details: [SPLITS.md](SPLITS.md).

### 2. Convert to the nnU-Net format
```bash
python 01_convert_dataset.py --isles-root /data/ISLES-2022 --splits splits/splits.json
```
Writes `Dataset502_ISLES2022_CV` into `$nnUNet_raw`: channel 0 = DWI, channel 1 = ADC, binary lesion label. ADC and the
mask are resampled onto the DWI grid if their geometry differs. The test patients go to `imagesTs`/`labelsTs`, all others
to `imagesTr`/`labelsTr`. The script refuses to write into a dataset folder that already contains data (to avoid mixing two
conversions); use `--force` to start clean.

### 3. Plan and preprocess
```bash
SPLITS_JSON=splits/splits.json ./02_plan_preprocess.sh
```
Runs `nnUNetv2_plan_and_preprocess` for `3d_fullres` and installs your folds as nnU-Net's `splits_final.json`. nnU-Net
computes dataset statistics over the training pool (not the test set), as is standard for nnU-Net.
Always verify with `python 11b_check_nnunet_splits.py --splits splits/splits.json`.

### 4. Train
```bash
./03b_train_all_folds.sh                       # all 5 folds, default trainer from env.sh
FOLD=2 ./03_train.sh                           # a single fold
./03b_train_all_folds.sh nnUNetTrainer_100epochs_save5     # another epoch budget
```
The number of epochs per fold is part of the trainer name: `nnUNetTrainer_<N>epochs_save5` with N in
50, 100, 150, 200, 250, 300, 400, 500, 750, 1000 (default 150). Change the default in `env.sh` (`NNUNET_TRAINER`) or pass it as
the first argument. Training uses nnU-Net's default recipe (SGD with Nesterov momentum, polynomial learning-rate decay,
Dice + cross-entropy loss with deep supervision, mixed precision, standard 3D augmentation). nnU-Net writes validation
predictions for every fold at the end of its training.

### 5. Predict the test set
```bash
python 04_predict.py --fold 0 1 2 3 4          # ensemble: nnU-Net averages the 5 models' probabilities
python 04_predict.py --fold 0                  # a single fold model
```
Output: `predictions/<trainer>_f<folds>_test/`. Useful options: `--no-tta` (faster), `--device cpu`, `--checkpoint`, `--output`.

### 6. Evaluate and analyse
```bash
python 12_cv_summary.py --test-pred ensemble=predictions/nnUNetTrainer_150epochs_save5_f01234_test
python 05_evaluate.py --pred predictions/nnUNetTrainer_150epochs_save5_f01234_test --gt "$nnUNet_raw/$DATASET_NAME/labelsTs"
python 09_volume_analysis.py --metrics predictions/nnUNetTrainer_150epochs_save5_f01234_test/metrics.csv
python 06_plot_training_curves.py --fold-dir "$nnUNet_results/$DATASET_NAME/nnUNetTrainer_150epochs_save5__nnUNetPlans__3d_fullres/fold_0"
python 07_plot_results.py --metrics predictions/nnUNetTrainer_150epochs_save5_f01234_test/metrics.csv
```
- `12_cv_summary.py`: per-fold validation table and mean +- std over the folds, plus the test-set results of any
  prediction folder you pass with `--test-pred LABEL=DIR` (can be given several times, e.g. ensemble and single folds).
  Writes `cv_summary.csv`.
- `05_evaluate.py`: per-patient metrics of one prediction folder -> `metrics.csv` and a summary.
- `09_volume_analysis.py`: results for small / medium / large lesions (`--edges 5 20` = bins < 5, 5-20, >= 20 mL).
- `06_plot_training_curves.py`, `07_plot_results.py`: figures in `figures/`.

## Looking at the results
| What | Where |
|---|---|
| Per-fold validation scores, mean +- std, test scores | printed by `12_cv_summary.py`, saved to `cv_summary.csv` |
| Per-patient metrics of a prediction folder | `metrics.csv` written by `05_evaluate.py` (columns: dice, precision, recall, accuracy, lesion_f1, avd_ml, ald, lesion counts and volumes) |
| Scores by lesion size | `09_volume_analysis.py` -> `volume_bins.csv` and `figures/fig3_volume_bins.png` |
| nnU-Net's own training curves and logs | `$nnUNet_results/$DATASET_NAME/<trainer>__nnUNetPlans__3d_fullres/fold_k/` (`progress.png`, `training_log_*.txt`) |
| Validation predictions of fold k | the `validation/` folder inside the same fold directory (`summary.json` holds nnU-Net's own voxel metrics) |
| Test predictions | `predictions/<trainer>_f<folds>_test/*.nii.gz` (open in ITK-SNAP / 3D Slicer together with the image) |

## Metrics
All metrics are computed **per patient on the full 3D volume at the original resolution**, then averaged over patients
(test set) or over folds (cross-validation; the mean of the per-fold means and their standard deviation, population std).

| Metric | Definition |
|---|---|
| **Dice** | `2*TP / (2*TP + FP + FN)` over voxels |
| **Precision** | `TP / (TP + FP)` over voxels |
| **Recall** | `TP / (TP + FN)` over voxels |
| **Accuracy** | `(TP + TN) / all voxels`. Lesions cover a tiny fraction of the brain, so this is close to 1 for every model and not informative |
| **Lesion F1** | 3D connected components (26-connectivity). A reference lesion is a true positive if any predicted voxel overlaps it; a predicted component without overlap is a false positive; a reference lesion without overlap is a false negative. `F1 = 2*TP / (2*TP + FP + FN)` |
| **Volume difference** | absolute difference of the total lesion volume in mL |
| **Lesion count difference** | absolute difference of the number of connected lesions |

Empty cases: if both the reference and the prediction are empty, Dice and lesion F1 are 1; if only one of them is empty, the
score is 0. The lesion F1 is a simple overlap-based implementation and may differ slightly from the official ISLES
challenge evaluation code; compare numbers produced by the same code.

## The shared split and reproducibility
Using the same seed in different code bases does **not** give the same split. The split is therefore created once by
`10_make_splits.py` and stored in `splits.json` together with a SHA-256 fingerprint of its content; everybody reads that file.
`11_check_splits.py` (standard library only, runs on Windows too) verifies the file, the fingerprint and that *your own*
train/validation/test lists are identical to the shared ones, whichever framework you use. See [SPLITS.md](SPLITS.md).

For the same reason, record the nnU-Net version, the trainer name (epochs per fold) and the commit of this repository next to
your results. GPU training is not bit-wise deterministic, so expect small run-to-run differences.

## Configuration
Set by `env.sh` / `env_cv.sh` (source them; they must be sourced again in every new terminal):

| Variable | Default | Meaning |
|---|---|---|
| `NNUNET_BASE` | `~/nnunet_data` | folder for `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` |
| `NNUNET_RESULTS` | `$NNUNET_BASE/nnUNet_results` | put checkpoints and logs elsewhere (e.g. a bigger disk) |
| `NNUNET_TRAINER` | `nnUNetTrainer_150epochs_save5` | trainer = epochs per fold, used by all scripts |
| `DATASET_ID` / `DATASET_NAME` | `501` / `Dataset501_ISLES2022` (`env_cv.sh` selects `502` / `Dataset502_ISLES2022_CV`) | active nnU-Net dataset |
| `nnUNet_n_proc_DA` | `8` | CPU workers for data augmentation; lower it if RAM or CPU is short |
| `nnUNet_compile` | unset | set to `f` to disable `torch.compile` (shorter start-up, slightly slower training) |

## Stopping and resuming
Checkpoints are written every 5 epochs. Interrupting training (Ctrl+C, reboot, crash) loses at most the last few epochs:

```bash
./03b_train_all_folds.sh        # simply run it again
```
Finished folds are skipped, an interrupted fold continues from its last checkpoint, and a fold whose training finished but
whose validation was interrupted only repeats the validation. To lose as little as possible, stop right after the log shows
a new epoch whose number is a multiple of 5. To keep training alive after closing the terminal, start it with
`nohup ./03b_train_all_folds.sh > train_log.txt 2>&1 &` (or inside `tmux`).

## Quick single-split run
For a fast experiment (one model instead of five), without the shared split:
```bash
source env.sh                                                   # Dataset501_ISLES2022
python 01_convert_dataset.py --isles-root /data/ISLES-2022      # random 200 train / 25 val / 25 test split (seed 42)
./02_plan_preprocess.sh
./03_train.sh                                                   # fold 0 only
python 04_predict.py --fold 0
python 05_evaluate.py --pred predictions/nnUNetTrainer_150epochs_save5_f0_test --gt "$nnUNet_raw/$DATASET_NAME/labelsTs"
```

## Google Colab
`colab_isles_nnunet_cv.ipynb` runs the 5-fold experiment on a Colab GPU. Create the upload package locally
(`source env_cv.sh && python 13_pack_for_colab.py --splits splits/splits.json`), put the two zip files in a Google Drive
folder, open the notebook in Colab and run the cells in order. Data live on Colab's local disk, checkpoints and results on
Drive, so training survives disconnects. Which GPUs you get and how long you can use them depends on your Colab plan.
Use the same nnU-Net version as in your local environment (`NNUNET_VERSION` in the notebook).

## Troubleshooting
| Symptom | Cause and fix |
|---|---|
| `Permission denied` when starting a `.sh` script | `chmod +x *.sh` |
| `nnUNetv2_...: command not found` | the conda environment is not active (`conda activate nnunet`) |
| `Could not find requested nnunet trainer ...` | the custom trainers are not installed in this environment: `python install_trainer.py` (`03_train.sh` does this automatically) |
| Scripts use the wrong dataset / `Did not find the expected number of training cases` | environment variables are per terminal. Run `source env_cv.sh` in each new terminal and check the line `>>> Active nnU-Net dataset: ...`. The conversion script refuses to write into a non-empty dataset; use `--force` to rebuild |
| `'a' cannot be empty unless no samples are taken`, or `0 validation cases` | nnU-Net got a split without validation patients. Install the folds: `python 02b_make_splits.py --splits splits/splits.json`, then `python 11b_check_nnunet_splits.py --splits splits/splits.json` |
| CUDA out of memory | close other GPU programs; lower `configurations -> 3d_fullres -> batch_size` in `$nnUNet_preprocessed/$DATASET_NAME/nnUNetPlans.json` (this changes the training recipe, note it in your report) |
| First epoch takes minutes | `torch.compile` warming up. `export nnUNet_compile=f` disables it |
| GPU utilisation is low | data augmentation is CPU-bound; check `nnUNet_n_proc_DA` and your CPU core count |
| Checkpoint file names differ (`.pth` vs `.safetensors`) | depends on the nnU-Net version; the scripts detect both |

## Repository layout
| File | Purpose |
|---|---|
| `env.sh`, `env_cv.sh` | environment variables (`env_cv.sh` selects the cross-validation dataset) |
| `install_trainer.py`, `nnUNetTrainer_save5.py` | custom trainers `nnUNetTrainer_<N>epochs_save5` (checkpoint every 5 epochs), installed into nnU-Net |
| `10_make_splits.py` | create the shared split (`splits.json`, `splits.csv`) |
| `11_check_splits.py` | verify the split and compare it with your own lists (standard library only) |
| `01_convert_dataset.py` | ISLES-2022 (BIDS) to nnU-Net raw format |
| `02_plan_preprocess.sh`, `02b_make_splits.py` | nnU-Net planning and preprocessing, install the folds as `splits_final.json` |
| `11b_check_nnunet_splits.py` | verify nnU-Net's split files against `splits.json` |
| `03_train.sh`, `03b_train_all_folds.sh` | train one fold / all five folds (resumable) |
| `04_predict.py` | inference, single model or ensemble |
| `05_evaluate.py` | per-patient metrics |
| `12_cv_summary.py` | cross-validation and test summary |
| `09_volume_analysis.py` | results by lesion size |
| `06_plot_training_curves.py`, `07_plot_results.py` | figures |
| `13_pack_for_colab.py`, `colab_isles_nnunet_cv.ipynb` | Google Colab workflow |
| `SPLITS.md` | how to share and verify the split |

## Citation
If you use this code, please also cite nnU-Net and the dataset:

- Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a self-configuring method for
  deep learning-based biomedical image segmentation. *Nature Methods*, 18, 203-211. <https://doi.org/10.1038/s41592-020-01008-z>
- Hernandez Petzsche, M. R., de la Rosa, E., Hanning, U., et al. (2022). ISLES 2022: A multi-center magnetic resonance imaging
  stroke lesion segmentation dataset. *Scientific Data*, 9, 762. <https://doi.org/10.1038/s41597-022-01875-5>
- de la Rosa, E., et al. (2025). DeepISLES: a clinically validated ischemic stroke segmentation model from the ISLES'22
  challenge. *Nature Communications*, 16, 7357 (requested by the dataset's Zenodo page).
