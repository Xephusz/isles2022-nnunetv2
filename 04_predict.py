#!/usr/bin/env python3
"""
Run inference on the held-out test cases (imagesTs) with a trained model.
Passing several folds runs an ENSEMBLE: nnU-Net averages the softmax probabilities of the fold models.

Usage:
  python 04_predict.py --fold 0 1 2 3 4                  # 5-fold ensemble (recommended)
  python 04_predict.py --fold 0                          # a single fold model
  python 04_predict.py --fold 0 1 2 3 4 --no-tta         # faster, without mirroring test-time augmentation
  python 04_predict.py --fold 0 --checkpoint checkpoint_best.pth --device cpu --output predictions/my_run

Defaults: trainer from $NNUNET_TRAINER, checkpoint_final.* (the file name differs between nnU-Net versions and is
detected automatically), output in predictions/<trainer>_f<folds>_test.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trainer", default=os.environ.get("NNUNET_TRAINER", "nnUNetTrainer_150epochs_save5"))
    ap.add_argument("--plans", default="nnUNetPlans")
    ap.add_argument("--fold", nargs="+", default=["0"],
                    help="one fold, or several for an ensemble, e.g. --fold 0 1 2 3 4")
    ap.add_argument("--checkpoint", default=None, help="checkpoint file name (default: checkpoint_final.*, auto-detected)")
    ap.add_argument("--input", type=Path, default=None, help="folder with the images (default: <raw>/<dataset>/imagesTs)")
    ap.add_argument("--output", type=Path, default=None, help="default: predictions/<trainer>_f<folds>_test")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                    help="use cpu to predict while the GPU is busy with training (slower)")
    ap.add_argument("--no-tta", action="store_true", help="disable mirroring test-time augmentation (faster)")
    args = ap.parse_args()

    try:
        name = os.environ["DATASET_NAME"]
        dataset_id = os.environ["DATASET_ID"]
        raw = Path(os.environ["nnUNet_raw"]) / name
        results = Path(os.environ["nnUNet_results"]) / name
    except KeyError:
        sys.exit("Environment not set. Run first:  source env_cv.sh")

    checkpoint = args.checkpoint
    if checkpoint is None:
        fold_dir = results / f"{args.trainer}__{args.plans}__3d_fullres" / f"fold_{args.fold[0]}"
        found = sorted(fold_dir.glob("checkpoint_final.*"))
        if not found:
            sys.exit(f"No checkpoint_final.* in {fold_dir} - is the training of fold {args.fold[0]} finished? "
                     "(use --checkpoint checkpoint_best.pth to predict with an unfinished model)")
        checkpoint = found[0].name

    inp = args.input or raw / "imagesTs"
    out = args.output or Path("predictions") / f"{args.trainer}_f{''.join(args.fold)}_test"
    out.mkdir(parents=True, exist_ok=True)

    cmd = [
        "nnUNetv2_predict",
        "-i", str(inp), "-o", str(out),
        "-d", dataset_id, "-c", "3d_fullres",
        "-tr", args.trainer, "-p", args.plans,
        "-f", *args.fold, "-chk", checkpoint,
        "-device", args.device,
    ]
    if args.no_tta:
        cmd.append("--disable_tta")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"\nPredictions written to {out}")


if __name__ == "__main__":
    main()
