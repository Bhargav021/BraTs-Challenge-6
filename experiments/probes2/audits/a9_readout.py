"""A9, exploratory, written after the verdicts: why did the readout improve while the scores fell? Decides nothing.

1. Case bootstrap of the val AUC change. 2. Val recall when each run's margin cut keeps as much NET as its C0 mean. Volumes: a9_volume.py."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
R = Path(__file__).parents[1] / "runs"
ARMS = {"C0": ("R1", "R4"), "B": ("R2", "R5"), "T": ("R3", "R6")}
T = {"ET": 1, "CC": 3, "ED": 4}
Z = {r: [np.load(f) for f in sorted((R / r / "features/val").glob("*.npz"))] for a in ARMS.values() for r in a}
Z = {r: [(a["vox_label"], a["vox_logit"].astype(float)) for a in z] for r, z in Z.items()}

def pooled(r, k, ix):
    y, s, w = [], [], []
    for i in ix:
        l, g = Z[r][i]
        for c in (2, k):
            m = l == c
            if m.any():
                y.append(np.full(m.sum(), c == k)); s.append(g[m, k] - g[m, 2]); w.append(np.full(m.sum(), 1 / m.sum()))
    return map(np.concatenate, (y, s, w))

def wq(s, w, q):
    o = np.argsort(s); c = np.cumsum(w[o]) / w.sum()
    return s[o][min(np.searchsorted(c, q), len(s) - 1)]

n = len(Z["R1"]); rng = np.random.default_rng(0); out = {}
def auc(r, k, ix):
    y, s, w = pooled(r, k, ix); return roc_auc_score(y, s, sample_weight=w)
boots = [rng.integers(0, n, n) for _ in range(300)]
for t, k in T.items():
    A = {r: np.array([auc(r, k, ix) for ix in boots]) for r in Z}
    P = {r: auc(r, k, range(n)) for r in Z}
    kept = {}
    for r in Z:
        y, s, w = pooled(r, k, range(n)); kept[r] = np.average(s[~y] <= 0, weights=w[~y])
    ref = np.mean([kept[r] for r in ARMS["C0"]])
    rec = {}
    for r in Z:
        y, s, w = pooled(r, k, range(n)); rec[r] = np.average(s[y] > wq(s[~y], w[~y], ref), weights=w[y])
    m = lambda d, a: np.mean([d[r] for r in ARMS[a]], 0)
    for a in ("B", "T"):
        d = m(A, a) - m(A, "C0")
        out[f"{t} {a}-C0"] = {"auc": float(m(P, a) - m(P, "C0")), "ci": np.percentile(d, [2.5, 97.5]).tolist(),
                              "recall_C0": float(m(rec, "C0")), "recall_at_C0_cut": float(m(rec, a)), "net_kept": float(ref)}
print(json.dumps(out, indent=0)); (Path(__file__).parent / "a9.json").write_text(json.dumps(out, indent=1))
