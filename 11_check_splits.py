#!/usr/bin/env python3
"""
Check the shared split file (splits.json) and verify that YOUR experiment uses exactly the same patients.

Pure standard library: works on Windows, Linux and macOS with Python 3.8+, no packages to install.
(On Windows you may need `py` instead of `python`.)

What it does
  1. checks that splits.json is internally consistent and has not been edited (SHA-256 fingerprint,
     disjoint folds, no test leakage, every patient in exactly one validation fold)
  2. optionally compares the file's fingerprint with the value the maintainer published (--sha256)
  3. optionally compares YOUR train/val/test lists with the shared split (--compare), whatever framework you use
  4. optionally matches the patient list with the dataset on disk (--isles-root)

Examples
  python 11_check_splits.py --splits splits.json --sha256 <fingerprint-from-the-maintainer>
  python 11_check_splits.py --splits splits.json --compare my_split.json
  python 11_check_splits.py --splits splits.json --isles-root /data/ISLES-2022

my_split.json format (patient ids may be written as sub-strokecase0001, ISLES_0001 or 0001 - only the trailing
number is used):
  {"test": ["0004", "0010", ...],
   "folds": [ {"train": [...], "val": [...]}, ... (5 entries) ]}

To create it from your own Python lists:
  import json
  json.dump({"test": test_ids, "folds": [{"train": tr, "val": va} for tr, va in folds]}, open("my_split.json", "w"))

Exit code: 0 = all checks passed, 1 = at least one check failed.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

try:  # never crash on exotic console encodings (e.g. Windows output redirected to a file)
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

failures = []


def ok(condition, message):
    print(("  [ OK ]  " if condition else "  [FAIL]  ") + message)
    if not condition:
        failures.append(message)
    return condition


def canonical(x):
    m = re.search(r"(\d+)$", str(x).strip())
    if not m:
        raise ValueError(f"cannot read a patient number from '{x}'")
    return f"sub-strokecase{int(m.group(1)):04d}"


def fingerprint(test, folds):
    payload = json.dumps({"test": test, "folds": folds}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def read_json(path):
    with open(path, encoding="utf-8-sig") as f:  # utf-8-sig also tolerates the BOM added by some Windows editors
        return json.load(f)


def normalise(test, folds):
    t = sorted(canonical(i) for i in test)
    f = [{"train": sorted(canonical(i) for i in fo["train"]), "val": sorted(canonical(i) for i in fo["val"])}
         for fo in folds]
    return t, f


def check_integrity(sp):
    print("\n[1] Integrity of splits.json")
    test, folds = sp["test"], sp["folds"]
    ok(fingerprint(test, folds) == sp["sha256"], "SHA-256 fingerprint matches the file content (file was not edited)")
    everyone = set(sp["volumes_ml"])
    ok(len(everyone) == sp["n_total"], f"{len(everyone)} patients in total")
    ok(len(folds) == sp["n_folds"], f"{len(folds)} folds")
    ok(len(test) == len(set(test)), f"test set has {len(test)} unique patients")
    pool = everyone - set(test)
    ok(not (set(test) & pool), "test set is disjoint from the cross-validation pool")
    all_val = []
    for k, fo in enumerate(folds):
        tr, va = set(fo["train"]), set(fo["val"])
        ok(not (tr & va) and not ((tr | va) & set(test)) and (tr | va) == pool,
           f"fold {k}: train {len(tr)} / val {len(va)} - disjoint, no test leakage, covers the whole pool")
        all_val += fo["val"]
    ok(sorted(all_val) == sorted(pool), "every pool patient is in exactly one validation fold")


def check_sha(sp, given):
    print("\n[2] Comparison with the published SHA-256")
    given = given.strip().lower()
    computed = fingerprint(sp["test"], sp["folds"])
    ok(len(given) >= 16 and computed.startswith(given),
       f"fingerprint of this file equals the published one (computed {computed[:16]}..., published {given[:16]}...)")


def check_disk(sp, root: Path):
    print("\n[3] Dataset on disk")
    on_disk = set()
    if root.exists():
        on_disk = {p.name for p in root.glob("sub-strokecase*") if any((root / "derivatives" / p.name).rglob("*"))}
    ids = set(sp["volumes_ml"])
    ok(ids == on_disk, f"patients in splits.json == patients with masks under {root} "
                       f"({len(ids)} vs {len(on_disk)}; missing: {sorted(ids - on_disk)[:5]}, extra: {sorted(on_disk - ids)[:5]})")


def check_compare(sp, path: Path):
    print(f"\n[4] Comparison with {path}")
    other = read_json(path)
    t, f = normalise(other["test"], other["folds"])
    ok(t == sorted(sp["test"]), f"test set identical (yours: {len(t)}, shared: {len(sp['test'])} patients)")
    ok(len(f) == len(sp["folds"]), f"number of folds identical ({len(f)})")
    for k, (a, b) in enumerate(zip(f, sp["folds"])):
        same = a["val"] == sorted(b["val"]) and a["train"] == sorted(b["train"])
        ok(same, f"fold {k}: train and validation lists identical")
        if a["val"] != sorted(b["val"]):
            print(f"          fold {k} validation difference (first 5): {sorted(set(a['val']) ^ set(b['val']))[:5]}")


def main():
    ap = argparse.ArgumentParser(description="Check the shared ISLES-2022 split", epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True, type=Path, help="the shared splits.json")
    ap.add_argument("--sha256", help="fingerprint published by the maintainer (at least the first 16 characters)")
    ap.add_argument("--compare", type=Path, help="JSON file with your own split")
    ap.add_argument("--isles-root", type=Path, help="ISLES-2022 folder on disk (optional)")
    args = ap.parse_args()

    sp = read_json(args.splits)
    print(f"Shared split: seed={sp['seed']}, sha256={sp['sha256'][:16]}...")
    check_integrity(sp)
    if args.sha256:
        check_sha(sp, args.sha256)
    if args.isles_root:
        check_disk(sp, args.isles_root)
    if args.compare:
        check_compare(sp, args.compare)

    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED - fix this before training"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
