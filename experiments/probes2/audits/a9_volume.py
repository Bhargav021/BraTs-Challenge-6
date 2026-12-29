"""A9 part 2, exploratory: final-label volume against GT per tissue, and size of CC/ET false alarms (cases without the tissue)."""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
R = Path(__file__).parents[1] / "runs"
ARMS = {"C0": ("R1", "R4"), "B": ("R2", "R5"), "T": ("R3", "R6")}

def conf(f):
    z = np.load(f)
    return np.bincount(z["gt"].astype(int).ravel() * 5 + z["pred_post"].ravel(), minlength=25).reshape(5, 5)

if __name__ == "__main__":
    out = {}
    with Pool(3) as p:
        for a, rs in ARMS.items():
            C = np.concatenate([p.map(conf, sorted((R / r / "preds").glob("*.npz"))) for r in rs]).astype(float)
            S = C.sum(0)
            for t, k in {"ET": 1, "NET": 2, "CC": 3, "ED": 4}.items():
                g, q = C[:, k].sum(1), C[:, :, k].sum(1)
                fa = q[(g == 0) & (q > 0)]
                out[f"{a} {t}"] = {"pred/gt": round(q.sum() / g.sum(), 3), "voxel_recall": round(S[k, k] / S[k].sum(), 3),
                                   "voxel_precision": round(S[k, k] / S[:, k].sum(), 3), "fa_median_vox": float(np.median(fa)) if len(fa) else 0,
                                   "pred_k_that_is_NET": round(S[2, k] / S[:, k].sum(), 3), "median_case_ratio": round(float(np.median(q[g > 10] / g[g > 10])), 2)}
    for k, v in out.items():
        print(k, v)
    (Path(__file__).parent / "a9_volume.json").write_text(json.dumps(out, indent=1))
