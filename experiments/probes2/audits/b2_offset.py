"""b2 task 2 + 4, exploratory: implied prior shift, NLL / Dice after offset correction, patient-offset variance. In-tumour only.

Feature files hold only voxels whose TRUE label is a tissue, so background false positives are invisible here.
NB pred_vox in the feature files is the ep095 patch-centring prediction, identical in all runs: not used."""
import json, os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
R = Path(__file__).parents[1] / "runs"
ARMS = {"C0": ("R1", "R4"), "B": ("R2", "R5"), "T": ("R3", "R6")}
T = {"ET": 1, "CC": 3, "ED": 4}
NB = 1000

def load(r, s):
    L, Z, C, W, G = [], [], [], [], []
    for i, f in enumerate(sorted((R / r / "features" / s).glob("*.npz"))):
        a = np.load(f); l = a["vox_label"].astype(int); g = a["gt_vox"].astype(float)
        n = np.bincount(l, minlength=5)
        L.append(l - 1); Z.append(a["vox_logit"][:, 1:].astype(float)); C.append(np.full(len(l), i)); W.append(g[l] / n[l]); G.append(g[1:])
    L, Z, C, W = map(np.concatenate, (L, Z, C, W)); G = np.array(G)
    return dict(l=L, z=Z, c=C, g=G, vox=W / W.sum(), case=W / G.sum(1)[C] / len(G))   # vox: pooled prior; case: every patient weight 1

D = {s: {r: load(r, s) for rs in ARMS.values() for r in rs} for s in ("train", "val")}
off = lambda p: np.array([p[0], 0, p[1], p[2]])
def nllv(d, p):
    z = d["z"] * np.exp(p[3]) + off(p); return logsumexp(z, 1) - z[np.arange(len(z)), d["l"]]
def fit(d, wt, temp, m=slice(None)):
    e = {k: d[k][m] for k in ("z", "l")}; w = d[wt][m]; w = w / w.sum()
    f = lambda p: w @ nllv(e, np.r_[p, 0] if not temp else p) + 1e-4 * np.sum(np.square(p))
    return np.r_[minimize(f, np.zeros(3 + temp), method="BFGS").x, [] if temp else [0]]
ZERO = np.zeros(4)
def crossfit(d, wt, temp, k=5):          # per-voxel params: fitted on the other 4/5 of the val patients
    fold = np.random.default_rng(0).permutation(len(d["g"])) % k
    P = [fit(d, wt, temp, fold[d["c"]] != j) for j in range(k)]
    return [P[j] for j in fold]          # params per case
def percase(d, P):
    """per case: mean NLL (case weights), estimated in-tumour Dice/pred volume/TP per tissue"""
    n = len(d["g"]); P = P if isinstance(P, list) else [P] * n
    p = np.array(P)[d["c"]]; z = d["z"] * np.exp(p[:, 3:]) + np.c_[p[:, 0], 0 * p[:, 0], p[:, 1], p[:, 2]]
    ll = logsumexp(z, 1) - z[np.arange(len(z)), d["l"]]; h = z.argmax(1)
    v = d["vox"]; tot = d["g"].sum()
    nll = np.bincount(d["c"], v * ll, n) / np.bincount(d["c"], v, n); nvox = np.bincount(d["c"], v, n)
    pv = np.array([np.bincount(d["c"], v * (h == k), n) for k in range(4)]).T * tot
    tp = np.array([np.bincount(d["c"], v * (h == k) * (d["l"] == k), n) for k in range(4)]).T * tot
    return dict(nll=nll, nvox=nvox, pv=pv, tp=tp, g=d["g"])

rng = np.random.default_rng(0); n = 39; BI = rng.integers(0, n, (NB, n))
ci = lambda x: [round(float(v), 3) for v in np.nanpercentile(x, (2.5, 97.5))]
out = {}
# 1. paired margin shift against C0 (same voxels in every run)
print("paired margin shift vs C0 on val (logits): on true-k voxels | on NET voxels ; pure offset => equal")
for s in ("train", "val"):
    for a in ("B", "T"):
        for t, k in T.items():
            d = D[s]["R1"]; mg = lambda r: D[s][r]["z"][:, k - 1] - D[s][r]["z"][:, 1]
            dm = np.mean([mg(r) for r in ARMS[a]], 0) - np.mean([mg(r) for r in ARMS["C0"]], 0)
            N = len(d["g"]); q = []
            for c in (k - 1, 1):
                m = d["l"] == c; cm = np.bincount(d["c"][m], dm[m], N) / np.maximum(np.bincount(d["c"][m], minlength=N), 1); has = d["g"][:, c] > 10
                b = rng.integers(0, N, (NB, N)); q += [round(float(cm[has].mean()), 2), ci([cm[i][has[i]].mean() if has[i].any() else np.nan for i in b])]
            out[f"shift {s} {t} {a}"] = q; print(s, t, a, *q)
# 2. offsets
g = D["train"]["R1"]["g"]; pres = g > 10; Pt = (pres / pres.sum(1, keepdims=True)).mean(0); pi = g.sum(0) / g.sum()
out["theory_offset_vs_NET"] = th = (np.log(Pt / pi) - np.log(Pt[1] / pi[1])).round(2).tolist(); print("theory log(balanced/true prior) ET NET CC ED", th)
FITS = {}
for s in ("train", "val"):
    for wt in ("vox", "case"):
        for temp in (0, 1):
            for a, rs in ARMS.items():
                P = [fit(D[s][r], wt, temp) for r in rs]; FITS[s, wt, temp, a] = P
                out[f"fit {s} {wt} T{temp} {a}"] = np.mean(P, 0).round(2).tolist(); print("fit", s, wt, "temp" if temp else "    ", a, "ET CC ED logscale", np.mean(P, 0).round(2))
# 3. NLL and Dice after correction
VAR = {"raw": lambda a, i, r: ZERO, "train-fit offset": lambda a, i, r: FITS["train", "case", 0, a][i],
       "val-crossfit offset": lambda a, i, r: crossfit(D["val"][r], "case", 0), "val-crossfit offset+temp": lambda a, i, r: crossfit(D["val"][r], "case", 1)}
def summ(q, i):
    o = {"nll_case": q["nll"][i].mean(), "nll_vox": (q["nll"][i] * q["nvox"][i]).sum() / q["nvox"][i].sum()}
    for t, k in {"ET": 0, "CC": 2, "ED": 3}.items():
        G, P_, X = q["g"][i, k], q["pv"][i, k], q["tp"][i, k]; h = G > 10
        o[f"{t} dice"] = (2 * X[h] / (P_[h] + G[h])).mean() if h.any() else np.nan
        # strict-like: false-alarm cases (tissue absent, > 10 estimated voxels) count as 0
        fa = (G == 0) & (P_ > 10); o[f"{t} dice0"] = (2 * X[h] / (P_[h] + G[h])).sum() / max(1, h.sum() + fa.sum()); o[f"{t} fa"] = fa.sum()
        o[f"{t} vol"] = P_.sum() / G.sum() if G.sum() else np.nan; o[f"{t} rec"] = X.sum() / G.sum() if G.sum() else np.nan; o[f"{t} prec"] = X.sum() / P_.sum() if P_.sum() else np.nan
    return o
for v, fn in VAR.items():
    Q = {a: [percase(D["val"][r], fn(a, i, r)) for i, r in enumerate(rs)] for a, rs in ARMS.items()}
    av = lambda a, i: {k: np.mean([summ(q, i)[k] for q in Q[a]]) for k in summ(Q[a][0], i)}
    pt = {a: av(a, np.arange(n)) for a in ARMS}; bo = {a: [av(a, i) for i in BI[:300]] for a in ARMS}
    print("==", v)
    for k in pt["C0"]:
        out[f"{v} | {k}"] = row = {**{a: round(float(pt[a][k]), 3) for a in ARMS}, **{f"{a}-C0": ci([x[k] - y[k] for x, y in zip(bo[a], bo["C0"])]) for a in ("B", "T")}}
        print(f"{k:9}", row)
# 4. variance split of the margin
print("== variance split (equal weight per case; sampled voxels)")
for s in ("train", "val"):
    for a in ("C0", "B"):
        for t, k in T.items():
            res = []
            for r in ARMS[a]:
                d = D[s][r]; m = d["z"][:, k - 1] - d["z"][:, 1]; o = {}
                mu, va = {}, {}
                for nm, c in ((t, k - 1), ("NET", 1)):
                    cs = [m[(d["c"] == i) & (d["l"] == c)] for i in range(len(d["g"]))]; cs = {i: x for i, x in enumerate(cs) if len(x) >= 10}
                    W_ = np.mean([x.var(ddof=1) for x in cs.values()]); B_ = np.var([x.mean() for x in cs.values()], ddof=1) - np.mean([x.var(ddof=1) / len(x) for x in cs.values()])
                    o[f"{'k' if c == k - 1 else 'NET'}_sd_between"], o[f"{'k' if c == k - 1 else 'NET'}_sd_within"] = np.sqrt(max(B_, 0)), np.sqrt(W_); mu[c] = cs
                both = sorted(set(mu[k - 1]) & set(mu[1])); o["n_both"] = len(both); o["n_k"] = len(mu[k - 1])
                o["icc_k"] = o["k_sd_between"]**2 / (o["k_sd_between"]**2 + o["k_sd_within"]**2); o["icc_NET"] = o["NET_sd_between"]**2 / (o["NET_sd_between"]**2 + o["NET_sd_within"]**2)
                o["gap_mean"] = np.mean([mu[k - 1][i].mean() - mu[1][i].mean() for i in both]); o["gap_sd_between"] = np.std([mu[k - 1][i].mean() - mu[1][i].mean() for i in both], ddof=1)
                mid = {i: (mu[k - 1][i].mean() + mu[1][i].mean()) / 2 for i in both}; o["midpoint_sd"] = np.std(list(mid.values()), ddof=1)
                def A(sh, ids=both):
                    y = np.concatenate([np.r_[np.ones(len(mu[k - 1][i])), np.zeros(len(mu[1][i]))] for i in ids]); x = np.concatenate([np.r_[mu[k - 1][i], mu[1][i]] - sh.get(i, 0) for i in ids])
                    w = np.concatenate([np.r_[np.full(len(mu[k - 1][i]), 1 / len(mu[k - 1][i])), np.full(len(mu[1][i]), 1 / len(mu[1][i]))] for i in ids]); return roc_auc_score(y, x, sample_weight=w)
                pc = [A({}, [i]) for i in both]; o["auc_pooled_both"] = A({}); o["auc_per_case_mean"] = np.mean(pc); o["auc_per_case_min"] = np.min(pc); o["auc_oracle_midpoint"] = A(mid)
                o["auc_minus_case_NET_mean(oracle)"] = A({i: mu[1][i].mean() for i in both})
                bs = [np.random.default_rng(j).choice(both, len(both)) for j in range(200)]
                o["_d"] = [np.mean([pc[both.index(i)] for i in b]) - A({}, list(b)) for b in bs]
                res.append(o)
            av = {q: round(float(np.mean([x[q] for x in res])), 3) for q in res[0] if q != "_d"}; av["per_case-pooled ci"] = ci(np.mean([x["_d"] for x in res], 0))
            out[f"var {s} {a} {t}"] = av; print(s, a, t, av)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
