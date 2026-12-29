"""2025 scorecard unchanged by the D-016 split: the pre-split lesion_scores vs the current one, case by case."""
import importlib.util, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from src.metrics import evaluate as new
spec = importlib.util.spec_from_file_location("old", Path(__file__).with_name("evaluate_pre_split.py"))
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
pred_dir, key = sys.argv[1:3]
F = ("dice", "nsd", "hd95", "n_gt", "n_tp", "n_fn", "n_fp", "n_gt_tiny")

def one(f):
    z = np.load(f); gt, pr, sp = z["gt"], z[key], tuple(float(s) for s in z["spacing"])
    bad = []
    for r, labs in new.REGIONS.items():
        g, p = np.isin(gt, labs), np.isin(pr, labs)
        a, b = old.lesion_scores(g, p, sp), new.lesion_scores(g, p, sp)
        bad += [(f.stem, r, k, a[k], b[k]) for k in F if a[k] != b[k]]
    return bad

if __name__ == "__main__":
    files = sorted(p for p in Path(pred_dir).glob("*.npz") if not p.name.startswith("."))
    with Pool(int(os.environ.get("EVAL_WORKERS", 3))) as pool: bad = sum(pool.map(one, files), [])
    print(f"{len(files)} cases x {len(new.REGIONS)} regions x {len(F)} fields = {len(files) * len(new.REGIONS) * len(F)} compared; differ: {len(bad)}")
    for x in bad[:10]: print("  ", x)
