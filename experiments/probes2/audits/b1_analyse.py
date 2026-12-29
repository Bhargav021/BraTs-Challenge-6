"""B1 data audit, step 2: npz from b1_extract -> b1_results.json. Uncertainty = case bootstrap (95%), classifiers = GroupKFold by patient.
run: python experiments/probes2/audits/b1_analyse.py OUT {geom|clf|icc|plot}"""
import json, pickle, sys, warnings
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
MODS = ["t1c", "t1n", "t2f", "t2w"]; rng = np.random.default_rng(0)


def boot(v, f=np.median, B=2000):
    """[estimate, lo, hi]; v = list of per-case values (or per-case arrays, concatenated)."""
    v = [np.atleast_1d(x) for x in v]; g = lambda i: float(f(np.concatenate([v[j] for j in i])))
    b = [g(rng.integers(0, len(v), len(v))) for _ in range(B)]
    return [round(x, 3) for x in (g(range(len(v))), *np.nanpercentile(b, [2.5, 97.5]))]


def icc_fit(groups):
    """one-way random effects (unbalanced): (between var, within var, ICC)."""
    n = np.array([len(g) for g in groups]); mu = np.array([g.mean() for g in groups]); N, k = n.sum(), len(n)
    msw = sum(((g - m) ** 2).sum() for g, m in zip(groups, mu)) / (N - k); gm = (n * mu).sum() / N
    n0 = (N - (n ** 2).sum() / N) / (k - 1); sb = max(0, ((n * (mu - gm) ** 2).sum() / (k - 1) - msw) / n0)
    return sb, msw, sb / (sb + msw)


def geom(R):
    o = {}; cc = [r for r in R if r["counts"][3] > 0]
    o["cases_any_cc"], o["cases_cc50comp"] = len(cc), sum(r.get("ncomp50_3", 0) > 0 for r in R)
    n = np.array([r["counts"][3] for r in cc], float); o["eff_cases"] = float(n.sum() ** 2 / (n ** 2).sum()); o["cc_total"] = int(n.sum()); o["top5_share"] = float(np.sort(n)[-5:].sum() / n.sum())
    o["any_cc_without_net"] = sum(r["counts"][2] == 0 for r in cc)
    by = {k: {} for k in (3, 2)}
    for r in R:
        for c in r.get("comps", []): by[c["lab"]].setdefault(r["cid"], []).append(c)
    for k, nm in ((3, "CC"), (2, "NET")):
        d = by[k].values(); o[nm] = {"n_comp50": sum(map(len, d)), "n_cases": len(d)}
        o[nm]["V_pct_10_25_50_75_90_max"] = np.percentile([c["V"] for x in d for c in x], [10, 25, 50, 75, 90, 100]).round().tolist()
        for q in ("sph", "bbox_fill", "hull_fill", "ell", "elong", "depth", "off"):
            o[nm][q] = boot([[c[q] for c in x] for x in d]); o[nm][q + "_iqr"] = np.percentile([c[q] for x in d for c in x], [25, 75]).round(3).tolist()
            big = [[c[q] for c in x if c["V"] >= 1000] for x in d]; big = [b for b in big if b]; o[nm][q + "_V1000"] = boot(big)
    d = by[3].values()
    o["comps_per_case"] = boot([[r["ncomp50_3"]] for r in R if r.get("ncomp50_3", 0)], np.mean); o["share_single"] = float(np.mean([r["ncomp50_3"] == 1 for r in R if r.get("ncomp50_3", 0)]))
    o["largest_share"] = boot([max(c["V"] for c in x) / r["counts"][3] for x in d for r in [next(q for q in R if q["cid"] == x[0]["cid"])]])
    # size-matched CC vs NET shape: AUC of each shape statistic within volume bins
    C, N = [c for x in by[3].values() for c in x], [c for x in by[2].values() for c in x]
    o["shape_auc_ccVSnet_size50_2000"] = {q: round(float(auc([1] * len(a) + [0] * len(b), a + b)), 3) for q in ("sph", "hull_fill", "ell") for a, b in [([c[q] for c in C if c["V"] < 2000], [c[q] for c in N if c["V"] < 2000])]}
    # average shape: leave-one-CASE-out mean of canonical shapes, thresholded at equal volume, vs ball vs ellipsoid (true size and centre given to all)
    X = np.array([c["can"] for c in C], np.float32); cid = np.array([c["cid"] for c in C]); g = np.sum((np.indices((24,) * 3) - 11.5) ** 2, 0); tot = X.sum(0); res = []
    for i, x in enumerate(X):
        t = x > .5; k = int(t.sum()); m = tot - X[cid == cid[i]].sum(0); dd = lambda s: t.ravel()[np.argsort(s.ravel())[:k]].mean(); res.append((dd(-m), dd(g)))
    res = np.array(res); per = lambda j: [res[cid == u, j] for u in np.unique(cid)]
    o["mean_shape_dice"], o["ball_dice"] = boot(per(0)), boot(per(1))
    # neighbours
    F = [np.array([c["faces"] for c in x]) for x in d]
    fr = [f / f.sum(1, keepdims=True) for f in F]
    for j, nm in enumerate(["BG", "ET", "NET", "CC", "ED"]):
        o[f"surf_{nm}_mean"] = boot([f[:, j] for f in fr], np.mean); o[f"surf_{nm}_touch"] = boot([f[:, j] > 0 for f in fr], np.mean)
    N2 = [np.array([c["faces"] for c in x]) for x in by[2].values()]; o["NET_surf_ET_mean"] = boot([(f / f.sum(1, keepdims=True))[:, 1] for f in N2], np.mean); o["NET_surf_BG_mean"] = boot([(f / f.sum(1, keepdims=True))[:, 0] for f in N2], np.mean)
    o["ET_surf_over50pct"] = boot([f[:, 1] > .5 for f in fr], np.mean); o["touch_ET_or_NET"] = boot([(f[:, 1] + f[:, 2]) > 0 for f in fr], np.mean); o["BG_under10pct"] = boot([f[:, 0] < .1 for f in fr], np.mean)
    o["ring_minus_core_t1cSubT1n"] = boot([[c["ring_ce"] - c["core_ce"] for c in x if c["ring_ce"] == c["ring_ce"]] for x in d]); o["NET_ring_minus_core"] = boot([[c["ring_ce"] - c["core_ce"] for c in x if c["ring_ce"] == c["ring_ce"]] for x in by[2].values() if any(c["ring_ce"] == c["ring_ce"] for c in x)])
    o["ring_brighter"] = boot([[c["ring_ce"] > c["core_ce"] for c in x if c["ring_ce"] == c["ring_ce"]] for x in d], np.mean)
    # edges
    G = [r["grad"] for r in R if "grad" in r]; o["edge_cases"] = len(G)
    for a, b in (("ccnet", "net_in"), ("ccnet", "cc_in"), ("etnet", "net_in"), ("ednet", "net_in")):
        H = [h for h in G if a in h and b in h]
        for m, nm in enumerate(MODS):
            A = [auc([1] * len(h[a]) + [0] * len(h[b]), np.r_[h[a][:, m], h[b][:, m]]) for h in H]
            o[f"edge_{a}_vs_{b}_{nm}"] = dict(n=len(H), auc=boot(A), ratio=boot([np.median(h[a][:, m]) / np.median(h[b][:, m]) for h in H]), hit_at_p90=boot([(h[a][:, m] > np.percentile(h[b][:, m], 90)).mean() for h in H]))
    st = [r for r in R if "step" in r]; o["step_over_netSD"] = {nm: dict(med=boot([r["step"][m] / r["net_sd"][m] for r in st]), frac_same_sign=boot([np.sign(r["step"][m]) == np.sign(np.median([q["step"][m] for q in st])) for r in st], np.mean), frac_abs_over1=boot([abs(r["step"][m] / r["net_sd"][m]) > 1 for r in st], np.mean)) for m, nm in enumerate(MODS)}
    for s in ("sv200", "sv1000"): o[s + "_dice_ceiling"] = boot([r[s + "_ceiling"] for r in R if s + "_ceiling" in r])
    return o


def oof(X, y, g, w, tr=None):
    """out-of-fold log-odds. tr: rows allowed for training."""
    p = np.zeros(len(y)); tr = np.ones(len(y), bool) if tr is None else tr
    for a, b in GroupKFold(5).split(X, y, g):
        a = a[tr[a]]; m = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=300)); m.fit(X[a], y[a], logisticregression__sample_weight=w[a]); p[b] = m.decision_function(X[b])
    return p


def clf(R):
    A = [r for r in R if "f" in r]; P = [r for r in A if r["y"].any()]; o = dict(n_cc_cases=len(P), n_net_only=len(A) - len(P))
    for r in A:                                           # balance per case: equal CC and NET counts
        y = r["y"]; i3, i2 = np.flatnonzero(y), np.flatnonzero(~y); k = min(len(i3), len(i2)) if len(i3) else 100
        r["keep"] = np.concatenate([rng.choice(i3, k, False), rng.choice(i2, k, False)]) if len(i3) else rng.choice(i2, min(100, len(i2)), False)
    def build(cs, keys, ref=None, scale=None):
        out = []
        for r in cs:
            x = np.concatenate([r["f"][k][r["keep"]] - (r[ref] if ref and k[0] in "zm" or ref and k[:2] == "sv" else 0) for k in keys], 1)
            if scale: x = x / np.tile(np.maximum(r[scale], .05), len(keys))
            out.append(x)
        return np.concatenate(out)
    y = np.concatenate([r["y"][r["keep"]] for r in P]); g = np.concatenate([[i] * len(r["keep"]) for i, r in enumerate(P)]); w = 1 / np.bincount(g)[g]
    # negatives from patients without a cyst: does CC-ness also stay low there?
    yA = np.concatenate([r["y"][r["keep"]] for r in A]); gA = np.concatenate([[i] * len(r["keep"]) for i, r in enumerate(A)]); wA = 1 / np.bincount(gA)[gA]
    wA = np.where(yA, wA / wA[yA].sum(), wA / wA[~yA].sum())
    refs = {"z": (None, None), "own_NET_GT": ("net_med", None), "own_NET_GT_iqr": ("net_med", "net_iqr"), "WT_med": ("wt_med", None), "WT_med_iqr": ("wt_med", "wt_iqr"), "CSF": ("csf", None)}
    ok = all("csf" in r for r in A); o["csf_all_cases"] = ok; S = {}
    def run(nm, keys, ref=None, scale=None, extra=None):
        X = build(P, keys, ref, scale)
        if extra is not None: X = np.c_[X, extra(P)]
        S[nm] = oof(X, y, g, w); pc = [auc(y[g == i], S[nm][g == i]) for i in range(len(P))]
        o[nm] = dict(per_case=boot(pc, np.mean), per_case_below_0p7=float(np.mean(np.array(pc) < .7)))
        XA = build(A, keys, ref, scale)
        if extra is not None: XA = np.c_[XA, extra(A)]
        S["all_" + nm] = oof(XA, yA, gA, wA)
    for k, (r, s) in refs.items(): run("vox_" + k, ["z"], r, s)
    refx = lambda ks: (lambda cs: np.concatenate([np.repeat(np.concatenate([r[k] for k in ks])[None], len(r["keep"]), 0) for r in cs]))
    run("vox_z+freeRefs(WT,CSF)", ["z"], None, None, refx(["wt_med", "csf"]))
    run("std3", ["s3"]); run("std5", ["s5"]); run("vox_z+std3+std5", ["z", "s3", "s5"])
    for k in ("m3", "m5", "m9", "sv200", "sv1000"): run(k + "_z", [k])
    run("m9_WT", ["m9"], "wt_med"); run("m5+std5_WT", ["m5", "s5"], "wt_med"); run("m5+std5_z", ["m5", "s5"])
    run("multi_z", ["z", "m3", "m5", "m9", "sv1000", "s3", "s5"])
    run("pos_atlas", ["pos"]); run("depth_off", ["depth", "off"]); run("vox_z+depth_off", ["z", "depth", "off"])
    # single-modality marginal AUC of raw z
    X = build(P, ["z"]); o["single_modality"] = {m: dict(pooled=round(float(auc(y, X[:, j], sample_weight=w)), 3), per_case=boot([auc(y[g == i], X[g == i, j]) for i in range(len(P))], np.mean)) for j, m in enumerate(MODS)}
    # pooled AUC with a paired case bootstrap
    base = {k: "vox_z" for k in S if not k.startswith("all_")}
    names = list(base); B = 300; T = {k: [] for k in S}; idx = [np.flatnonzero(g == i) for i in range(len(P))]; idA = [np.flatnonzero(gA == i) for i in range(len(A))]
    for b in range(B + 1):
        c = range(len(P)) if b == 0 else rng.integers(0, len(P), len(P)); ii = np.concatenate([idx[j] for j in c])
        c = range(len(A)) if b == 0 else rng.integers(0, len(A), len(A)); ia = np.concatenate([idA[j] for j in c])
        for k in names: T[k].append(auc(y[ii], S[k][ii], sample_weight=w[ii])); T["all_" + k].append(auc(yA[ia], S["all_" + k][ia], sample_weight=wA[ia]))
    f = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
    for k in names:
        t, a = np.array(T[k]), np.array(T["all_" + k]); o[k].update(pooled=f(t), gain_vs_vox_z=f(t - T["vox_z"]), pooled_with_noncyst_patients=f(a), gain_all=f(a - np.array(T["all_vox_z"])))
    # region oracle: whole-CC mean vs whole-NET mean, one pair per case (perfect grouping, name only)
    M = np.concatenate([[r["f"]["z"][r["y"]].mean(0), r["f"]["z"][~r["y"]].mean(0)] for r in P]); yy = np.tile([1, 0], len(P)) == 1; gg = np.repeat(np.arange(len(P)), 2)
    for nm, ref in (("z", None), ("WT", "wt_med"), ("CSF", "csf")):
        MM = M - (np.repeat([r[ref] for r in P], 2, 0) if ref else 0); q = oof(MM, yy, gg, np.ones(len(yy))); bb = []
        for b in range(500): i = rng.integers(0, len(P), len(P)); i = np.r_[2 * i, 2 * i + 1]; bb.append(auc(yy[i], q[i]))
        o["oracle_region_" + nm] = dict(pooled=[round(float(v), 3) for v in (auc(yy, q), *np.percentile(bb, [2.5, 97.5]))], paired_right=boot(q[::2] > q[1::2], np.mean))
    # all-or-nothing check on the voxel model: spread of per-case recall at the pooled threshold 0
    rec = np.array([(S["vox_z"][(g == i) & y] > 0).mean() for i in range(len(P))]); o["vox_z_recall_per_case_pct10_50_90"] = np.percentile(rec, [10, 50, 90]).round(3).tolist()
    # csf proxy reliability
    cs = np.array([r["csf"] for r in A]); lr = np.array([r["csf_lr"] for r in A]); nm_ = np.array([r["net_med"] for r in A]); wm = np.array([r["wt_med"] for r in A]); cc = np.array([r["f"]["z"][r["y"]].mean(0) for r in P]); cp = np.array([r["csf"] for r in P]); wp = np.array([r["wt_med"] for r in P]); np_ = np.array([r["net_med"] for r in P])
    o["csf_proxy"] = dict(n_vox_pct=np.percentile([r["csf_n"] for r in A], [0, 5, 50, 95]).tolist(), under200=int(sum(r["csf_n"] < 200 for r in A)), median=np.median(cs, 0).round(2).tolist(), between_sd=cs.std(0).round(3).tolist(), split_half_r=[round(float(1 - lr[:, m].var() / 4 / cs[:, m].var()), 3) for m in range(4)], largest_comp_share=float(np.median([r["csf_big"] for r in A])),
        central_share=boot([float((np.abs(r["csf_pos"][:, 0] - .5) < .15).mean()) for r in A]), low_third_share=boot([float((r["csf_pos"][:, 2] < .33).mean()) for r in A]))
    o["cc_mean_between_patient_sd"] = dict(z=cc.std(0).round(3).tolist(), minus_csf=(cc - cp).std(0).round(3).tolist(), minus_wt=(cc - wp).std(0).round(3).tolist(), minus_net=(cc - np_).std(0).round(3).tolist(), corr_cc_csf=[round(float(np.corrcoef(cc[:, m], cp[:, m])[0, 1]), 2) for m in range(4)], corr_cc_net=[round(float(np.corrcoef(cc[:, m], np_[:, m])[0, 1]), 2) for m in range(4)], median_cc_minus_csf=np.median(cc - cp, 0).round(2).tolist(), median_cc_minus_net=np.median(cc - np_, 0).round(2).tolist())
    return o


def icc(R):
    P = [r for r in R if "f" in r and r["y"].any()]; o = dict(n=len(P)); V = np.array([r["counts"][3] for r in P], float); betas = np.linspace(0, 1.2, 13)
    Y = {nm: [r["f"]["z"][r["y"], m] for r in P] for m, nm in enumerate(MODS)}
    Y["t2w-WT"] = [r["f"]["z"][r["y"], 3] - r["wt_med"][3] for r in P]; Y["t2f-WT"] = [r["f"]["z"][r["y"], 2] - r["wt_med"][2] for r in P]; Y["std5_t2w"] = [r["f"]["s5"][r["y"], 3] for r in P]
    lags = np.array([1, 2, 3, 4, 6, 8, 12])
    for nm, G in Y.items():
        sb, sw, ic = icc_fit(G); bs = []
        for _ in range(300): i = rng.integers(0, len(G), len(G)); bs.append(icc_fit([G[j] for j in i])[2])
        d = dict(ICC=[round(float(x), 3) for x in (ic, *np.percentile(bs, [2.5, 97.5]))])
        d["n_eff_simple"] = {v: round(v / (1 + (v - 1) * ic), 2) for v in (50, 500, 5000, 50000)}
        # does the size of a lesion shift its mean or its spread? (weights change the target if so)
        mu = np.array([g.mean() for g in G]); d["r_mean_logV"] = round(float(np.corrcoef(mu, np.log(V))[0, 1]), 2); d["r_absdev_logV"] = round(float(np.corrcoef(abs(mu - np.median(mu)), np.log(V))[0, 1]), 2)
        if nm in MODS:
            m = MODS.index(nm); rho = np.array([r["acov"][:, m] / r["var_in"][m] for r in P if r["acov"][0, 4] > 0 and r["big_V"] >= 500]); cn = np.array([r["acov"][:, 4] for r in P if r["acov"][0, 4] > 0 and r["big_V"] >= 500])
            rh = np.array([np.median(rho[cn[:, j] > 50, j]) for j in range(len(lags))]); d["autocorr"] = dict(zip(map(int, lags), rh.round(2)))
            pos = rh > .05; L = -np.sum(lags[pos] ** 2) / np.sum(lags[pos] * np.log(rh[pos])); d["corr_length_vox"] = round(float(L), 2); vc = 8 * np.pi * L ** 3   # integral of exp(-r/L)
            sb2 = sb; varm = sb2 + sw * np.minimum(1, vc / V); d["spatial_samples_per_cyst"] = {v: round(max(1, v / vc), 1) for v in (50, 500, 5000, 50000)}
        else: varm = sb + sw * np.minimum(1, 100 / V)
        pv = [float((V ** (2 * (1 - b)) * varm).sum() / (V ** (1 - b)).sum() ** 2) for b in betas]; opt = 1 / (1 / varm).sum()
        d["var_vs_best_by_beta"] = {round(float(b), 1): round(q / opt, 2) for b, q in zip(betas, pv)}; d["best_beta"] = round(float(betas[int(np.argmin(pv))]), 1)
        o[nm] = d
    o["eff_patients_by_beta"] = {round(float(b), 2): round(float((V ** (1 - b)).sum() ** 2 / (V ** (2 * (1 - b))).sum()), 1) for b in (0, .25, .5, .75, 1)}
    # direct test: train the CC/NET classifier with per-case weight V^(1-beta), score held-out patients
    y = np.concatenate([r["y"] for r in P]); g = np.concatenate([[i] * len(r["y"]) for i, r in enumerate(P)]); o["beta_test"] = {}
    X = np.concatenate([np.c_[r["f"]["m3"], r["f"]["s5"]] for r in P]); q0 = None; n3 = np.array([r["y"].sum() for r in P]); n2 = np.array([(~r["y"]).sum() for r in P])
    for b in (0, .25, .5, .75, 1):
        W = V ** (1 - b); w = np.where(y, W[g] / n3[g], W[g] / n2[g]); w = w / w.mean(); s = oof(X, y, g, w); pc = np.array([auc(y[g == i], s[g == i]) for i in range(len(P))])
        ba = np.array([((s[(g == i) & y] > 0).mean() + (s[(g == i) & ~y] <= 0).mean()) / 2 for i in range(len(P))]); q0 = ba if q0 is None else q0
        o["beta_test"][b] = dict(balanced_acc=boot(ba, np.mean), gain_vs_beta0=boot(ba - q0, np.mean), recall=boot([(s[(g == i) & y] > 0).mean() for i in range(len(P))], np.mean), per_case_auc=boot(pc, np.mean))
    return o


def plot(R, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    S = [r for r in R if "snap" in r and r["cid"]][::max(1, len(R) // 12)][:12]; f, a = plt.subplots(4, 6, figsize=(15, 11))
    for k, r in enumerate(S):
        for j in (0, 1):
            x = a[k // 3, (k % 3) * 2 + j]; x.imshow(r["snap"][j].T.astype(float), cmap="gray", origin="lower", vmin=-1.5, vmax=3); x.axis("off"); x.set_title(f"{r['cid'][10:15]} n={r['csf_n']}", fontsize=7)
            if j == 0: x.contour(r["snap"][2].T, [.5], colors="r", linewidths=.6); x.contour(r["snap"][3].T > 0, [.5], colors="c", linewidths=.6)
    f.tight_layout(); f.savefig(out, dpi=70)


if __name__ == "__main__":
    d = Path(sys.argv[1]); R = [pickle.load(open(p, "rb")) for p in sorted(d.glob("*.pkl"))]; k = sys.argv[2]; print(k, len(R))
    if k == "plot": plot(R, d.parent / "b1_csf.png"); sys.exit()
    o = {"geom": geom, "clf": clf, "icc": icc}[k](R); Path(__file__).with_name(f"b1_{k}.json").write_text(json.dumps(o, indent=1, default=float))
    for a, b in o.items(): print(a, json.dumps(b, default=float))
