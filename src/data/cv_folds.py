"""Five patient-level folds of the labelled cases (docs/PROBE-PROTOCOL-3.md section 3), in the splits.json schema.

usage: python -m src.data.cv_folds   -> configs/cv5/fold0.json .. fold4.json; refuses to overwrite
"""
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPLITS, OUT = REPO / "configs/splits.json", REPO / "configs/cv5"
AUDIT = REPO / "experiments/b0/eval_kaggle/eval/labels/label_audit.json"    # voxels = ET, NET, CC, ED
MIN_VOX = 10


def patient(case_id):
    return case_id.rsplit("-", 1)[0]


def stratum(a):
    return a["voxels"][2] > MIN_VOX, a["voxels"][3] > MIN_VOX


def make(splits, audit, seed=0):
    ids = sorted(splits["train_ids"] + splits["val_ids"])
    # ponytail: every patient has one scan in this data; group scans by patient here if that changes
    if len({patient(i) for i in ids}) != len(ids):
        raise ValueError("a patient has more than one scan: scans of a patient must share a fold")
    random.Random(seed).shuffle(ids)
    ids.sort(key=lambda i: stratum(audit[i]))    # stable: random order inside a stratum, then dealt out in turn
    folds = []
    for k in range(5):
        val = sorted(ids[k::5])
        train = sorted(set(ids) - set(val))
        folds.append({"version": 1, "seed": seed, "source": f"src/data/cv_folds.py: fold {k} of 5 over train+val of configs/splits.json, "
                      "stratified by CC > 10 and ED > 10 voxels. Do not regenerate.", "train_ids": train, "val_ids": val,
                      "excluded_ids": splits["excluded_ids"], "n_train": len(train), "n_val": len(val)})
    return folds


def main():
    audit = json.loads(AUDIT.read_text())
    OUT.mkdir(exist_ok=True)
    for k, f in enumerate(make(json.loads(SPLITS.read_text()), audit)):
        with open(OUT / f"fold{k}.json", "x") as h:
            json.dump(f, h, indent=1)
        n = {t: sum(audit[i]["voxels"][j] > MIN_VOX for i in f["val_ids"]) for t, j in (("ET", 0), ("CC", 2), ("ED", 3))}
        print(f"fold{k}: train {f['n_train']} val {f['n_val']}  cases > {MIN_VOX} voxels: {n}")


if __name__ == "__main__":
    main()
