"""Is CC / ED / ET vs NET a ranking, a cut-off or a patient-shift problem? Same val voxels for every row (G1 sampling).
usage: a6_indicators.py <G1 dir> <a6 dump dir>. Exploratory (not pre-registered); val cases are few, read the CIs."""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from src.probe_linear import auc, case_weights, fit_linear
G, A = map(Path, sys.argv[1:3])
ck = torch.load("../kaggle_upload/b0-snapshots-50-100/ep095.pt", map_location="cpu", weights_only=False)["model"]
last = max(int(k.split(".")[1]) for k in ck if k.startswith("seg."))
W, b = ck[f"seg.{last}.weight"][:, :, 0, 0, 0].numpy(), ck[f"seg.{last}.bias"].numpy()
def load(s):
    d = {k: [] for k in ("lab", "case", "logit", "raw", "rel", "geo", "dec4", "pred")}
    for i, f in enumerate(sorted((G / s).glob("*.npz"))):
        z, a = np.load(f), np.load(A / s / f.name)
        assert np.array_equal(z["vox_label"], a["lab"]) and np.allclose(z["vox_raw"][:, :4], a["raw"], atol=2e-2), f
        x = z["vox_dec4"].astype(np.float32)
        for k, v in dict(lab=a["lab"], case=np.full(len(x), i), logit=x @ W.T + b, raw=z["vox_raw"].astype(np.float32), rel=a["rel"], geo=a["geo"], dec4=x, pred=a["pred"]).items(): d[k].append(v)
    return {k: np.concatenate(v) for k, v in d.items()}
T, V = load("train"), load("val"); out = {}
print("head reproduces prediction (before post-processing):", (V["logit"].argmax(1) == V["pred"]).mean().round(3))
def bal(y, s): return ((s[y] > 0).mean() + (s[~y] <= 0).mean()) / 2
def cut(y, s):
    c = np.quantile(s, np.linspace(.01, .99, 99)); return c[np.argmax([bal(y, s - t) for t in c])]
rng = np.random.default_rng(0)
for name, k in (("CC", 3), ("ED", 4), ("ET", 1)):
    t, v = np.isin(T["lab"], (2, k)), np.isin(V["lab"], (2, k)); yt, yv, cv, ct = T["lab"][t] == k, V["lab"][v] == k, V["case"][v], T["case"][t]
    w = case_weights(T["lab"][t], ct); w = w / np.where(yt, w[yt].sum(), w[~yt].sum())  * len(w) / 2
    mt, mv = T["logit"][t][:, k] - T["logit"][t][:, 2], V["logit"][v][:, k] - V["logit"][v][:, 2]
    own = cut(yt, mt); rows = {"network margin": mv}
    F = lambda D, m, ks: np.hstack([D[x][m] for x in ks]).astype(np.float32)
    for lab, ks in (("raw", ["raw"]), ("tumour-relative", ["rel"]), ("geometry", ["geo"]), ("rel+geo", ["rel", "geo"]), ("raw+rel+geo", ["raw", "rel", "geo"])):
        rows["GBT " + lab] = np.log((p := np.clip(HGB(max_iter=150, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=1., random_state=0).fit(F(T, t, ks), yt, w).predict_proba(F(V, v, ks))[:, 1], 1e-6, 1 - 1e-6)) / (1 - p))
    rows["LR dec4"] = fit_linear(F(T, t, ["dec4"]), yt, w).decision_function(F(V, v, ["dec4"]))
    z = lambda s: (s - s.mean()) / s.std()
    rows["network + GBT all"] = z(mv) + z(rows["GBT raw+rel+geo"])
    both = [c for c in np.unique(cv) if yv[cv == c].sum() >= 10 and (~yv[cv == c]).sum() >= 10]
    boots = [rng.integers(0, V["case"].max() + 1, V["case"].max() + 1) for _ in range(500)]
    ix = [np.concatenate([np.flatnonzero(cv == c) for c in bb]) for bb in boots]; ref = np.array([auc(yv[i], mv[i]) for i in ix])
    o = {"val_cases_with_class": int(len(np.unique(cv[yv]))), "train_auc_network": auc(yt, mt), "balanced_acc": {"train cut 0": bal(yt, mt), "val cut 0": bal(yv, mv), "val, cut fitted on train": bal(yv, mv - own), "val, best possible single cut": bal(yv, mv - cut(yv, mv)), "val, best cut per case": float(np.mean([bal(yv[cv == c], mv[cv == c] - cut(yv[cv == c], mv[cv == c])) for c in both])), "val, cut 0, same cases": float(np.mean([bal(yv[cv == c], mv[cv == c]) for c in both]))},
         "recall_cut0": {"train": float((mt[yt] > 0).mean()), "val": float((mv[yv] > 0).mean())}, "offset_from_train": float(own), "auc": {}}
    for r, s in rows.items():
        d = np.array([auc(yv[i], s[i]) for i in ix]) - ref
        o["auc"][r] = [auc(yv, s), float(np.mean([auc(yv[cv == c], s[cv == c]) for c in both])), *np.nanpercentile(d, (2.5, 97.5)).tolist()]
    c1 = np.array([mv[yv & (cv == c)].mean() for c in np.unique(cv[yv])]); o["case_mean_margin_on_true_class"] = c1.round(1).tolist()
    out[name] = o; print(f"\n== {name} vs NET", {a: q for a, q in o.items() if a != "auc"})
    print("   AUC val pooled | within-case | CI of pooled minus network")
    for r, q in o["auc"].items(): print(f"   {r:22} {q[0]:.3f} | {q[1]:.3f} | [{q[2]:+.3f}, {q[3]:+.3f}]")
Path("experiments/probes/audits/a6.json").write_text(json.dumps(out, indent=1))
