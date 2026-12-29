"""Real-data check: trainer checkpoint-score path vs evaluate.py on the same B0 predictions."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, "codebase")
pred_dir, key, scorecard = sys.argv[1:4]

def one(f):
    import Bratsv18 as B
    z = np.load(f)
    return B._eval_single_case_metrics(z[key].astype(np.int64), z["gt"].astype(np.int64), spacing=tuple(float(s) for s in z["spacing"]))

if __name__ == "__main__":
    import Bratsv18 as B
    files = sorted(p for p in Path(pred_dir).glob("*.npz") if not p.name.startswith("."))
    with Pool(int(os.environ.get("EVAL_WORKERS", 3))) as pool:
        per = pool.map(one, files)
    _, cd, lm = B._aggregate_case_metrics(per)
    t = B.combined_score(cd, lm)
    e = json.load(open(scorecard))["summary"]["checkpoint_score"]
    print(f"trainer {t:.12f}  evaluate {e:.12f}  diff {abs(t - e):.2e}  cases {len(files)}")
