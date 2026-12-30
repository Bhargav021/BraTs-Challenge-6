"""CPU learning curve of the tissue READOUT only (no network is retrained): held-out voxel AUC against number of training patients.

Features: experiments/probes3/t_check/auc/features.npz (out-of-fold P0 softmax and z-scored inputs, inside the predicted tumour).
For each cv5 fold a logistic regression is fitted on 26, 52, 104 or all other patients (5 nested draws) and tested on the fold's patients.
Limit: the P0 features themselves come from ~207-patient networks, so this cannot show what more patients do to the network.
Voxel-AUC estimates, not challenge scores.
"""
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
d = np.load(HERE.parents[1] / "experiments/probes3/t_check/auc/features.npz")
rng = np.random.default_rng(0)
keep = (d["meta"][:, 2] == 0) & (rng.random(len(d["meta"])) < np.minimum(1, 300 / d["meta"][:, 5]))   # about 300 voxels per patient and tissue
M, X = d["meta"][keep], d["X"][keep]
SETS, SIZES, out = {"raw": [0, 1, 2, 3], "net+raw": [7, 8, 9, 10, 11, 0, 1, 2, 3]}, (26, 52, 104, None), {}
for task, pos in (("CC", 3), ("ED", 4), ("ET", 1)):
    s = np.isin(M[:, 3], (pos, 2))
    m, x = M[s], X[s]
    y, _, inv = m[:, 3] == pos, *np.unique(m[:, [0, 3]], axis=0, return_inverse=True)
    w = 1 / np.bincount(inv.ravel())[inv.ravel()]
    for name, cols in SETS.items():
        res = {n: [] for n in SIZES}
        for rep in range(5):
            for n in SIZES:
                if n is None and rep:
                    continue
                score = np.empty(len(y))
                for k in range(5):
                    te = m[:, 1] == k
                    order = np.random.default_rng(100 * rep + k).permutation(np.unique(M[M[:, 1] != k, 0]))
                    tr = np.isin(m[:, 0], order[:n])
                    c = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
                    c.fit(x[tr][:, cols], y[tr], standardscaler__sample_weight=w[tr], logisticregression__sample_weight=w[tr] / w[tr].mean())
                    score[te] = c.decision_function(x[te][:, cols])
                res[n].append(roc_auc_score(y, score, sample_weight=w))
        out[f"{task} {name}"] = {str(n or "all"): [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)] for n, v in res.items()}
        print(task, name, out[f"{task} {name}"], flush=True)
# input signature of each tissue: median over patients of the patient's mean z-score, true tumour voxels
sig, G = {}, d["meta"][:, 2] == 1
for t, c in (("ET", 1), ("NET", 2), ("CC", 3), ("ED", 4)):
    q = G & (d["meta"][:, 3] == c) & (d["meta"][:, 4] >= 10)
    _, g = np.unique(d["meta"][q, 0], return_inverse=True)
    z = np.stack([np.bincount(g, d["X"][q, j]) / np.bincount(g) for j in range(4)], 1)
    sig[t] = {"patients": len(z), **{mod: [round(float(v), 2) for v in np.percentile(z[:, j], (50, 25, 75))] for j, mod in enumerate(("t1c", "t1n", "t2f", "t2w"))}}
    print(t, sig[t])
(HERE / "readout_curve.json").write_text(json.dumps({"auc_mean_sd_over_draws": out, "tissue_z_median_q1_q3": sig}, indent=1))
