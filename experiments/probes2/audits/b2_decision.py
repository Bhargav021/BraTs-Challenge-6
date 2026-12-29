"""b2 task 3: Dice-optimal volume rule under between-patient margin offsets (simulation), and the presence cut from the scorecards."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm
H = Path(__file__).parent; J = json.loads((H / "b2_offset.json").read_text()); out = {}; rng = np.random.default_rng(0)
# CC share of tumour in patients that have CC (train cases)
F = []
for f in sorted((H.parent / "runs/R1/features/train").glob("*.npz")):
    g = np.load(f)["gt_vox"].astype(float); F += [g[3] / (g[3] + g[2])] if g[3] > 10 else []
F = np.array(F); out["cc_share_quartiles"] = np.percentile(F, (25, 50, 75)).round(3).tolist()
def rule(p):      # best top-n by 2S/(n+P); returns threshold
    s = np.sort(p)[::-1]; d = 2 * np.cumsum(s) / (np.arange(1, len(s) + 1) + s.sum()); i = d.argmax(); return s[i], d[i]
p = rng.beta(.3, 1, 20000); t, d = rule(p); assert abs(t - d / 2) < 2e-3   # threshold = half the optimal expected Dice
def sim(v, scale, common, NP=600, N=4000):
    sn, sc, wn, wc, gap = v["NET_sd_between"] * scale, v["k_sd_between"] * scale, v["NET_sd_within"], v["k_sd_within"], v["gap_mean"]
    R = {k: [] for k in ("oracle offsets+rule", "population calib+rule", "population calib+0.5", "true volume, own ranking")}
    lo = np.log(F.mean() / (1 - F.mean())); E = []
    for _ in range(NP):
        f = rng.choice(F); y = rng.random(N) < f
        if not y.any(): continue
        a = rng.normal(0, sn); c = a if common else rng.normal(0, sc)
        m = np.where(y, gap + c + wc * rng.standard_normal(N), a + wn * rng.standard_normal(N))
        L = lambda mc, sdc, mn, sdn, l: 1 / (1 + np.exp(-np.clip(norm.logpdf(m, mc, sdc) - norm.logpdf(m, mn, sdn) + l, -50, 50)))
        po = L(gap + c, wc, a, wn, np.log(f / (1 - f)) if f < 1 else 50); sm = sn if common else sc
        pp = L(gap, np.hypot(wc, sm), 0, np.hypot(wn, sn), lo)
        D = lambda h: 2 * (h & y).sum() / (h.sum() + y.sum()); tp, dp = rule(pp)
        R["oracle offsets+rule"].append(D(po >= rule(po)[0])); R["population calib+rule"].append(D(pp >= tp)); R["population calib+0.5"].append(D(pp > .5)); E.append(dp)
        R["true volume, own ranking"].append(D(m >= np.sort(m)[-y.sum()]))
    return {**{k: [round(float(np.mean(x)), 3), round(float(np.std(x) / len(x)**.5), 3)] for k, x in R.items()}, "claimed Dice of rule": round(float(np.mean(E)), 3)}
for a in ("C0", "B"):
    for t in ("CC",):
        v = J[f"var val {a} {t}"]
        for common in (False, True):
            for sc in (0, .5, 1):
                k = f"{a} {t} {'common shift (sd of NET)' if common else 'separate class shifts'} x{sc}"; out[k] = sim(v, sc, common); print(k, out[k])
# presence cut q* = M / (M + D1)
for r in ("R1", "R4", "R2", "R5"):
    S = json.loads((H.parent / "runs" / r / "scorecard.json").read_text())["cases"]
    for t in ("ET", "CC", "ED"):
        c = [x[t] for x in S.values()]
        for nm, val in (("Dice", lambda x: x["global_dice"]), ("composite", lambda x: np.mean([x[k] for k in ("f1_ckpt", "global_dice", "global_nsd") if x[k] is not None]))):
            sc = [x for x in c if x["global_dice"] is not None]; M = np.mean([val(x) for x in sc]); hit = [val(x) for x in sc if x["gt_any"] and x["pred_any"]]
            out[f"{r} {t} {nm}"] = o = dict(M=round(float(M), 3), D1=round(float(np.mean(hit)), 3), q=round(float(M / (M + np.mean(hit))), 3), n_hit=len(hit), n_fa=sum(x["pred_any"] and not x["gt_any"] for x in c), n_miss=sum(x["gt_any"] and not x["pred_any"] for x in c)); print(r, t, nm, o)
# case bootstrap of the CC / ET variance shares and of the oracle-midpoint gain, arm C0 and B, val
R_ = H.parent / "runs"
from sklearn.metrics import roc_auc_score
for a, rs in {"C0": ("R1", "R4"), "B": ("R2", "R5")}.items():
    for t, k in (("ET", 1), ("CC", 3)):
        X = []
        for r in rs:
            q = {}
            for f in sorted((R_ / r / "features/val").glob("*.npz")):
                z = np.load(f); m = z["vox_logit"][:, k].astype(float) - z["vox_logit"][:, 2]; l = z["vox_label"]
                if (l == k).sum() >= 10 and (l == 2).sum() >= 10: q[f.stem] = (m[l == k], m[l == 2])
            X.append(q)
        ids = sorted(X[0])
        def st(ids):
            o = []
            for q in X:
                u = [q[i] for i in ids]; w = np.concatenate([np.r_[np.full(len(x), 1 / len(x)), np.full(len(y), 1 / len(y))] for x, y in u]); Y = np.concatenate([np.r_[np.ones(len(x)), np.zeros(len(y))] for x, y in u])
                A = lambda sh: roc_auc_score(Y, np.concatenate([np.r_[x, y] - (x.mean() + y.mean()) / 2 * sh for x, y in u]), sample_weight=w)
                bk = max(0, np.var([x.mean() for x, _ in u], ddof=1) - np.mean([x.var(ddof=1) / len(x) for x, _ in u])); wk = np.mean([x.var(ddof=1) for x, _ in u])
                shift = np.var([(x.mean() + y.mean()) / 2 for x, y in u], ddof=1); gapv = np.var([x.mean() - y.mean() for x, y in u], ddof=1) / 4
                o.append([bk / (bk + wk), shift / (shift + gapv), A(0), A(1) - A(0)])
            return np.mean(o, 0)
        P = st(ids); B = np.array([st(rng.choice(ids, len(ids))) for _ in range(200)]); lo, hi = np.nanpercentile(B, (2.5, 97.5), 0)
        out[f"boot {a} {t}"] = {n: [round(float(x), 3) for x in (P[i], lo[i], hi[i])] for i, n in enumerate(("between share of tissue margin", "shift share of (shift+gap/2) variance", "AUC", "oracle-shift AUC gain"))}; print(a, t, len(ids), out[f"boot {a} {t}"])
(H / "b2_decision.json").write_text(json.dumps(out, indent=1))
