#!/usr/bin/env python3
"""
Create THE shared split for all experiments: a fixed test set + 5 cross-validation folds.
Run this ONCE, then share splits.json (and splits.csv) with everybody whose results should be comparable.
Nobody should regenerate it - the file, not the seed, is the source of truth.

Design
  * patient-level split (one patient = one sub-strokecaseXXXX folder)
  * canonical IDs = BIDS folder names, e.g. "sub-strokecase0001"
  * stratified by ground-truth lesion volume (default bins: <5 mL, 5-20 mL, >=20 mL), so the test set and
    every fold contain a similar mix of small / medium / large lesions
  * pure-Python RNG (random.Random(seed)) on SORTED ids -> independent of OS, folder order, numpy/torch/sklearn versions
  * the result is written to a file together with a SHA-256 fingerprint; that file is the source of truth

Usage:
  python 10_make_splits.py --isles-root /path/to/ISLES-2022
Outputs: splits.json, splits.csv  (default in ./splits/)
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def find_mask(root: Path, sub: Path):
    d = root / "derivatives" / sub.name
    if not d.exists():
        return None
    for f in sorted(d.rglob("*")):
        n = f.name.lower()
        if f.is_file() and n.endswith((".nii", ".nii.gz")) and any(k in n for k in ("msk", "mask", "lesion")):
            return f
    return None


def lesion_volume_ml(path: Path) -> float:
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj)
    voxel_mm3 = float(np.prod(img.header.get_zooms()[:3]))
    return float((arr > 0).sum() * voxel_mm3 / 1000.0)


def volume_bin(v: float, edges) -> int:
    return sum(v >= e for e in edges)


def quotas(sizes, total):
    """Largest-remainder allocation of `total` items over bins of given sizes."""
    n = sum(sizes)
    raw = [total * s / n for s in sizes]
    q = [int(x) for x in raw]
    order = sorted(range(len(sizes)), key=lambda i: (-(raw[i] - q[i]), i))
    for i in order[: total - sum(q)]:
        q[i] += 1
    return q


def fingerprint(test, folds) -> str:
    payload = json.dumps({"test": test, "folds": folds}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--isles-root", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--bins", type=float, nargs="+", default=[5, 20], help="volume bin edges in mL")
    ap.add_argument("--out-dir", type=Path, default=Path("splits"))
    args = ap.parse_args()

    # ---- 1. discover patients + lesion volumes (sorted -> deterministic) ----
    vols = {}
    for sub in sorted(args.isles_root.glob("sub-strokecase*")):
        m = find_mask(args.isles_root, sub)
        if m is None:
            print(f"WARNING: no mask for {sub.name}, patient skipped")
            continue
        vols[sub.name] = lesion_volume_ml(m)
    ids = sorted(vols)
    if len(ids) < args.n_test + args.n_folds:
        sys.exit(f"Only {len(ids)} patients found - check --isles-root")
    print(f"{len(ids)} patients with masks")

    edges = sorted(args.bins)
    n_bins = len(edges) + 1
    by_bin = [[i for i in ids if volume_bin(vols[i], edges) == b] for b in range(n_bins)]
    print("patients per volume bin:", {f"bin{b}": len(x) for b, x in enumerate(by_bin)})

    rng = random.Random(args.seed)

    # ---- 2. stratified test set ----
    q = quotas([len(x) for x in by_bin], args.n_test)
    test, pool_per_bin = [], []
    for b, members in enumerate(by_bin):
        members = members[:]            # already sorted
        rng.shuffle(members)
        test += members[: q[b]]
        pool_per_bin.append(members[q[b]:])
    test = sorted(test)

    # ---- 3. stratified folds on the remaining patients (round-robin keeps fold sizes balanced) ----
    fold_of, k = {}, 0
    for members in pool_per_bin:
        for pid in members:             # members already shuffled
            fold_of[pid] = k % args.n_folds
            k += 1
    pool = sorted(fold_of)
    folds = []
    for f in range(args.n_folds):
        val = sorted(p for p in pool if fold_of[p] == f)
        folds.append({"train": sorted(p for p in pool if fold_of[p] != f), "val": val})

    # ---- 4. self-check ----
    assert len(set(test)) == len(test) and not (set(test) & set(pool))
    assert sorted(test + pool) == ids
    assert sorted(sum((f["val"] for f in folds), [])) == pool

    out = {
        "description": "Shared ISLES-2022 split: fixed test set + k-fold CV on the rest. Do not regenerate; share this file.",
        "seed": args.seed, "n_total": len(ids), "n_test": len(test), "n_folds": args.n_folds,
        "volume_bin_edges_ml": edges,
        "sha256": fingerprint(test, folds),
        "test": test, "folds": folds,
        "volumes_ml": {i: round(vols[i], 4) for i in ids},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "splits.json", "w") as f:
        json.dump(out, f, indent=1)
    test_set = set(test)
    with open(args.out_dir / "splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "volume_ml", "volume_bin", "role"])
        for i in ids:
            role = "test" if i in test_set else f"val_fold{fold_of[i]}"
            w.writerow([i, f"{vols[i]:.4f}", volume_bin(vols[i], edges), role])

    # ---- 5. summary ----
    print(f"\ntest: {len(test)} patients, per bin {[sum(volume_bin(vols[i], edges) == b for i in test) for b in range(n_bins)]}")
    for f, fo in enumerate(folds):
        cnt = [sum(volume_bin(vols[i], edges) == b for i in fo["val"]) for b in range(n_bins)]
        print(f"fold {f}: train {len(fo['train'])} / val {len(fo['val'])}   val per bin {cnt}")
    print(f"\nSHA-256: {out['sha256']}")
    print(f"Written: {args.out_dir / 'splits.json'} and splits.csv  -> share these, do not regenerate.")


if __name__ == "__main__":
    main()
