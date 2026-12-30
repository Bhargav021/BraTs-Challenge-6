"""Half of each cv5 training fold, drawn once (CARD.md) -> configs/half_data/fold{k}.json and HF{k}.yaml. Refuses to overwrite.

Not under src/: the kernel's code hash covers src/**, and it must stay equal to P0's.
104 patients = 52 per GPU x 8 patches = 416 steps per epoch, as P0 (104 per GPU x 4).
usage: python experiments/half_data/make_splits.py
"""
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.data.cv_folds import AUDIT, stratum  # noqa: E402

OUT, N, SEED = REPO / "configs/half_data", 104, 0


def half(ids, audit, seed, n=N):
    """n of ids, each CC/ED stratum at its share (largest remainder)."""
    groups = {}
    for i in sorted(ids):
        groups.setdefault(stratum(audit[i]), []).append(i)
    want = {s: n * len(g) / len(ids) for s, g in groups.items()}
    take = {s: int(w) for s, w in want.items()}
    for s in sorted(want, key=lambda s: take[s] - want[s])[: n - sum(take.values())]:
        take[s] += 1
    rng = random.Random(seed)
    return sorted(i for s in sorted(groups) for i in rng.sample(groups[s], take[s]))


def main():
    audit = json.loads(AUDIT.read_text())
    OUT.mkdir(exist_ok=True)
    for k in range(5):
        f = json.loads((REPO / f"configs/cv5/fold{k}.json").read_text())
        tr = half(f["train_ids"], audit, SEED + k)
        f |= {"source": f"experiments/half_data/make_splits.py: {N} of the {f['n_train']} train ids of configs/cv5/fold{k}.json, "
              f"stratified by CC > 10 and ED > 10 voxels, seed {SEED + k}. Val ids unchanged. Do not regenerate.",
              "train_ids": tr, "n_train": len(tr)}
        with open(OUT / f"fold{k}.json", "x") as h:
            json.dump(f, h, indent=1)
        y = (REPO / f"configs/probes3/P0F{k}.yaml").read_text().splitlines()
        body = [x for x in y if not x.startswith("#")]
        s = "\n".join(body).replace(f"configs/cv5/fold{k}.json", f"configs/half_data/fold{k}.json").replace(f"/working/P0F{k}", f"/working/HF{k}")
        with open(OUT / f"HF{k}.yaml", "x") as h:
            h.write(f"# HF{k}: P0F{k} with half of its training patients and twice the patches per patient, so the same 416 steps per epoch.\n"
                    f"# experiments/half_data/CARD.md; do not edit after the freeze.\n{s}\npatches_per_scan_train: 8   # P0: 4\n")
        n = {t: sum(audit[i]["voxels"][j] > 10 for i in tr) for t, j in (("ET", 0), ("CC", 2), ("ED", 3))}
        full = json.loads((REPO / f"configs/cv5/fold{k}.json").read_text())["train_ids"]
        print(f"fold{k}: {len(tr)} of {len(full)}  >10 voxels: {n}  full: "
              f"{ {t: sum(audit[i]['voxels'][j] > 10 for i in full) for t, j in (('ET', 0), ('CC', 2), ('ED', 3))} }")


if __name__ == "__main__":
    main()
