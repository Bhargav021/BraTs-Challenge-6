"""a6 with true class volumes: each sampled voxel stands for n_class,case / n_sampled voxels. Two-class view (class k vs NET),
so an ESTIMATE of the labelling part only, not a score. Cut fitted on train (in-sample for the network, stated), read on val.
Also the implicit weights of the loss: voxel share per class and effective number of patients behind it."""
import sys, json
from pathlib import Path
import numpy as np
src = Path("experiments/probes/audits/a6_indicators.py").read_text().split("rng = np.random")[0]
exec(src)   # loaders, head weights, T and V
from sklearn.model_selection import GroupKFold
def vox(s): return np.stack([np.load(f)["gt_vox"] for f in sorted((G / s).glob("*.npz"))])
NT, NV = vox("train"), vox("val")
tot = NT.sum(0); print("train voxel share % bg/ET/NET/CC/ED", (100 * tot / tot.sum()).round(3), " inside tumour %", (100 * tot[1:] / tot[1:].sum()).round(1))
for k, n in ((1, "ET"), (2, "NET"), (3, "CC"), (4, "ED")):
    x = NT[:, k].astype(float); print(n, "cases >10:", int((x > 10).sum()), " effective patients (voxel-weighted):", round(x.sum() ** 2 / (x ** 2).sum(), 1))
def curve(D, N, k, s, cuts):
    """(mean est. Dice on cases with > 10 voxels, share of class-free cases with > 1% of NET called k) per cut"""
    di, fa = [], []
    m = np.isin(D["lab"], (2, k)); y, c = D["lab"][m] == k, D["case"][m]
    for i in np.unique(c):
        a, b = s[(c == i) & y], s[(c == i) & ~y]
        fp = np.array([(b > t).mean() if len(b) else 0 for t in cuts]) * N[i, 2]
        if N[i, k] > 10 and len(a):
            tp = np.array([(a > t).mean() for t in cuts]) * N[i, k]; di.append(2 * tp / (tp + fp + N[i, k]))
        elif N[i, k] == 0: fa.append(fp > .01 * N[i, 2])
    return np.mean(di, 0), np.mean(fa, 0), len(di), len(fa)
for name, k in (("CC", 3), ("ED", 4), ("ET", 1)):
    t, v = np.isin(T["lab"], (2, k)), np.isin(V["lab"], (2, k)); yt = T["lab"][t] == k
    w = case_weights(T["lab"][t], T["case"][t]); w = w / np.where(yt, w[yt].sum(), w[~yt].sum()) * len(w) / 2
    X = lambda D, m: np.hstack([D["raw"][m], D["rel"][m], D["geo"][m]]).astype(np.float32)
    mk = lambda: HGB(max_iter=150, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=1., random_state=0)
    lo = lambda m, x: np.log((p := np.clip(m.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)) / (1 - p))
    x, oof = X(T, t), np.zeros(t.sum())
    for a, b in GroupKFold(5).split(x, groups=T["case"][t]): oof[b] = lo(mk().fit(x[a], yt[a], w[a]), x[b])
    S = {"network": (T["logit"][t][:, k] - T["logit"][t][:, 2], V["logit"][v][:, k] - V["logit"][v][:, 2]), "cues (GBT)": (oof, lo(mk().fit(x, yt, w), X(V, v)))}
    S["network/6 + cues"] = tuple(a / 6 + b for a, b in zip(*S.values()))
    for r, (st, sv) in S.items():
        cuts = np.r_[0, np.quantile(st, np.linspace(.02, .98, 97))]
        dt, ft, n1, n2 = curve(T, NT, k, st, cuts); dv, fv, m1, m2 = curve(V, NV, k, sv, cuts); j, o = dt.argmax(), dv.argmax()
        print(f"{name} {r:17} train Dice@0 {dt[0]:.3f} best {dt[j]:.3f} (cut {cuts[j]:+.1f}) | val({m1}) @0 {dv[0]:.3f} @train-cut {dv[j]:.3f} oracle {dv[o]:.3f} (cut {cuts[o]:+.1f}) | false-alarm cases val({m2}) @0 {fv[0]:.2f} @train-cut {fv[j]:.2f} oracle {fv[o]:.2f}")
