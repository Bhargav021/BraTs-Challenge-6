"""B1 follow-up: paired gains of tumour-median reference and texture, plus split-half reliability of the fluid proxy. run: ... OUT"""
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from b1_analyse import auc, oof, boot
rng = np.random.default_rng(1)
A = [r for p in sorted(Path(sys.argv[1]).glob("*.pkl")) if "f" in (r := pickle.load(open(p, "rb")))]; o = {}
q = [r for r in A if r["csf_n"] >= 200]; cs, lr = np.array([r["csf"] for r in q]), np.array([r["csf_lr"] for r in q])
o["proxy_split_half_reliability"] = (1 - lr.var(0) / 4 / cs.var(0)).round(2).tolist(); o["proxy_n"] = len(q)
P = [r for r in A if r["y"].any()]; d = np.array([r["f"]["z"][r["y"]].mean(0) - r["csf"] for r in P]); o["cyst_flair_over1_above_fluid"] = boot(list(d[:, 2] > 1), np.mean)
keep = []
for r in A:
    i3, i2 = np.flatnonzero(r["y"]), np.flatnonzero(~r["y"]); k = min(len(i3), len(i2)) if len(i3) else min(100, len(i2))
    keep.append(np.r_[rng.choice(i3, k, False) if len(i3) else i3, rng.choice(i2, k, False)])
F = {"z": ("z", 0, 0), "z_WT": ("z", 1, 0), "z+s5": ("z", 0, 1), "z+s5_WT": ("z", 1, 1), "m5+s5": ("m5", 0, 1), "m5+s5_WT": ("m5", 1, 1), "m5_WT": ("m5", 1, 0)}
for tag, cs_ in (("cystcases", [i for i, r in enumerate(A) if r["y"].any()]), ("all", list(range(len(A))))):
    y = np.concatenate([A[i]["y"][keep[i]] for i in cs_]); g = np.concatenate([[j] * len(keep[i]) for j, i in enumerate(cs_)]); w = 1 / np.bincount(g)[g]; w = np.where(y, w / w[y].sum(), w / w[~y].sum()); w /= w.mean(); S = {}
    for n, (k, wt, s) in F.items():
        S[n] = oof(np.concatenate([np.c_[A[i]["f"][k][keep[i]] - (A[i]["wt_med"] if wt else 0), A[i]["f"]["s5"][keep[i]][:, :4 * s]] for i in cs_]), y, g, w)
    ix = [np.flatnonzero(g == j) for j in range(len(cs_))]; T = {n: [] for n in S}
    for b in range(301):
        ii = np.concatenate([ix[j] for j in (range(len(ix)) if b == 0 else rng.integers(0, len(ix), len(ix)))])
        for n in S: T[n].append(auc(y[ii], S[n][ii], sample_weight=w[ii]))
    f = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]; T = {n: np.array(v) for n, v in T.items()}
    o[tag] = {**{n: f(v) for n, v in T.items()}, **{f"{a} - {b}": f(T[a] - T[b]) for a, b in (("z+s5_WT", "z+s5"), ("m5+s5_WT", "m5+s5"), ("z+s5_WT", "z_WT"), ("m5_WT", "z_WT"), ("m5+s5_WT", "z+s5_WT"))}}
Path(__file__).with_suffix(".json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=0))
