# Sharing and verifying the cross-validation split

Comparable results require **identical train / validation / test patients**. "We all used seed 42" is not enough:
different libraries (`random`, `numpy`, `torch`, `scikit-learn`) turn the same seed into different permutations, and the
order of a directory listing differs between operating systems. So the split is generated **once**, stored in a file, and
everybody reads that file.

## What is shared
| File | Purpose |
|---|---|
| `splits.json` | the split: a fixed test set and 5 cross-validation folds (`{"train": [...], "val": [...]}` each) |
| `splits.csv` | the same information as a table (`case_id, volume_ml, volume_bin, role`), handy for Excel / pandas |
| SHA-256 fingerprint | printed by `10_make_splits.py` and stored in `splits.json["sha256"]`; publish it next to the file |
| `11_check_splits.py` | verification tool, pure standard library (Windows, Linux, macOS, Python 3.8+) |

Patient ids are the BIDS folder names, e.g. `sub-strokecase0001`.

## How the split is built (`10_make_splits.py`)
* patient level (one patient = one `sub-strokecaseXXXX` folder), seed 42
* default: 50 test patients and 200 pool patients in 5 folds (160 train / 40 validation each)
* stratified by reference lesion volume (< 5 mL, 5-20 mL, >= 20 mL), so the test set and every fold contain a similar
  mix of small, medium and large lesions
* deterministic: sorted patient ids and Python's `random.Random(seed)`; the same input always yields the same file

## Verify the file you received
```bash
python 11_check_splits.py --splits splits.json --sha256 <fingerprint published by the maintainer>
```
It must end with `ALL CHECKS PASSED`.

## Use it in your own code (any framework)
```python
import json
sp = json.load(open("splits.json", encoding="utf-8"))

test_ids = sp["test"]                         # touch these only for the final evaluation
for k in range(sp["n_folds"]):
    train_ids = sp["folds"][k]["train"]
    val_ids = sp["folds"][k]["val"]
    # ... train fold k ...
```
Rules: never train on, validate on or select a model with test patients; do not reshuffle or re-split; keep all slices /
patches of a patient in the same set.

## Verify that your own lists match (before training)
Write the lists you actually use to a JSON file ...
```python
import json
json.dump({"test": test_ids, "folds": [{"train": tr, "val": va} for tr, va in folds]}, open("my_split.json", "w"))
```
... and compare:
```bash
python 11_check_splits.py --splits splits.json --compare my_split.json
```
Ids may be written as `sub-strokecase0001`, `ISLES_0001` or `0001`; only the trailing number is used. Any difference is
reported per fold.

## What to report
* per-fold validation scores and their mean +- std over the 5 folds
* test-set scores of the 5-fold ensemble (average of the fold models' probabilities, threshold 0.5) and, optionally, of the
  individual fold models
* epochs per fold, input channels (e.g. DWI + ADC) and the evaluation code used (`05_evaluate.py` defines the metrics of
  this repository)
