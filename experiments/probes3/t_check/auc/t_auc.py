"""T check, AUC part (PROTOCOL-T-CHECK.md: Data, Region and features, Tests). Voxel-AUC estimates, not challenge scores.

Does log(x_m / median_T x_m) for m in t1c, t2f, t2w add CC-vs-NET information beyond the P0 network's own softmax?
  extract: per case self-checks + sampled voxel table -> features.npz, checks.json (3 workers)
  fit:     cross-fitted (cv5 folds) LR + HGB, patient-weighted pooled AUC, paired patient-cluster bootstrap -> results.json
usage (repo root, PYTHONPATH=$PWD:$PWD/Evals): python experiments/probes3/t_check/auc/t_auc.py extract|fit
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
RUNS = REPO / "experiments/probes3/runs"
BASE = Path("/home/bhargav/BraTS2025/cache_v2/base")
CAP, SEED, NBOOT = 3000, 0, 2000
REL = [0, 2, 3]                       # MODS = (t1c, t1n, t2f, t2w) -> t1c, t2f, t2w
COLS = ["z_t1c", "z_t1n", "z_t2f", "z_t2w", "rel_t1c", "rel_t2f", "rel_t2w", *(f"logp{c}" for c in range(5))]
SETS = {"raw": range(0, 4), "raw+rel": range(0, 7), "net": range(7, 12),
        "net+raw": [*range(7, 12), *range(0, 4)], "net+raw+rel": range(0, 12)}
TASKS = {"CC_vs_NET": 3, "ED_vs_NET": 4, "ET_vs_NET": 1}   # positive label; negative is NET (2)
REGIONS = {0: "pred_tumour", 1: "gt_tumour"}


def cases():
    out = []
    for k in range(5):
        out += [(c, k) for c in json.loads((REPO / f"configs/cv5/fold{k}.json").read_text())["val_ids"]]
    return out


def extract_case(arg):
    from src.data.preprocess import load_case, normalize
    from src.pp_tune import CURRENT, apply_rule  # the D-019 rule, the tuner's exact function
    i, (cid, k) = arg
    z = np.load(RUNS / f"P0F{k}/maps/{cid}.npz")
    ix, shape, gt = z["ix"].astype(np.int64), tuple(int(s) for s in z["shape"]), z["gt"]
    c = load_case(BASE / f"{cid}.pt")
    img, lab, mask = c["image"].numpy(), c["label"].numpy().reshape(-1), c["mask"].numpy().reshape(-1)
    raw_full = np.zeros(lab.size, np.uint8)
    raw_full[ix] = z["raw"]
    post_full = apply_rule(raw_full.reshape(shape), CURRENT).reshape(-1) if tuple(img.shape[1:]) == shape else None
    p = z["p"].astype(np.float32)
    s = p.sum(0)
    co = np.stack(np.unravel_index(ix, shape), 1)
    edge = np.minimum(co, np.array(shape) - 1 - co).min(1)
    p /= np.maximum(s, 1e-12)
    am = p.argmax(0)
    chk = dict(case=cid, fold=k,
               shape_ok=tuple(img.shape[1:]) == shape,
               gt_ok=bool((lab[ix] == gt).all()),
               gt_tumour_outside_ix=int((lab > 0).sum() - (gt > 0).sum()),
               post_ok=post_full is not None and bool((post_full[ix] == z["post"]).all()),
               post_outside_ix=-1 if post_full is None else int(np.count_nonzero(post_full) - np.count_nonzero(post_full[ix])),
               raw_vs_argmax_mismatch=int((am != z["raw"]).sum()),
               ix_rule_violations=int(((z["p"][0] >= 0.99) & (gt == 0) & (z["post"] == 0)).sum()),
               psum_min=float(s.min()), psum_lt099=int((s < 0.99).sum()),
               psum_lt099_max_edge_dist=int(edge[s < 0.99].max()) if (s < 0.99).any() else -1,
               psum_lt099_in_T=int(((s < 0.99) & (am > 0)).sum()), n_ix=len(ix), n_T=int((am > 0).sum()))
    if not (chk["shape_ok"] and chk["gt_ok"] and chk["post_ok"] and chk["gt_tumour_outside_ix"] == 0 and chk["post_outside_ix"] == 0):
        return chk, None
    x, m, st = img.reshape(4, -1)[:, ix].astype(np.float32), mask[ix], c["stats"]
    zf = normalize(x, st, m)                                              # the z-scored input the network saw
    lo, hi = (np.asarray(st[q], np.float32)[:, None] for q in ("lo", "hi"))
    cl = np.clip(np.where(m, x, lo), lo, hi)[REL]                         # clamped raw, as normalize clamps it
    eps = 1e-3 * hi[REL]  # ponytail: lo is 0 in this cache, so log needs a floor; floored count reported
    cl_f = np.maximum(cl, eps)
    logp = np.log(np.clip(p, 1e-7, None))
    rng = np.random.default_rng(SEED)
    rows, n_floor = [], 0
    for r, R in ((0, am > 0), (1, gt > 0)):                               # region T: predicted (primary), GT (secondary)
        if not R.any():
            continue
        rel = np.log(cl_f / np.median(cl_f[:, R], axis=1, keepdims=True))
        for t in (1, 2, 3, 4):
            sel = np.flatnonzero(R & (gt == t))
            if not len(sel):
                continue
            n_all = len(sel)
            if n_all > CAP:
                sel = np.sort(rng.choice(sel, CAP, replace=False))
            n_floor += int((cl[:, sel] < eps).any(0).sum())
            meta = np.tile(np.array([[i, k, r, t, n_all, len(sel)]], np.int32), (len(sel), 1))
            rows.append((meta, np.concatenate([zf[:, sel], rel[:, sel], logp[:, sel]]).T.astype(np.float32)))
    chk["n_floored_sampled"] = n_floor
    return chk, rows


def extract():
    cs = cases()
    missing = [c for c, k in cs if not (RUNS / f"P0F{k}/maps/{c}.npz").exists()]
    extra = sorted({p.stem for p in RUNS.glob("P0F*/maps/*.npz")} - {c for c, _ in cs})
    assert not missing and not extra, f"maps vs folds: missing {missing}, extra {extra}"
    checks, metas, feats = [], [], []
    with Pool(3, maxtasksperchild=25) as pool:
        for n, (chk, rows) in enumerate(pool.imap(extract_case, enumerate(cs)), 1):
            checks.append(chk)
            for mt, f in rows or []:
                metas.append(mt)
                feats.append(f)
            if n % 20 == 0:
                print(n, len(cs), flush=True)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1))
    bad = [c["case"] for c in checks if not (c["shape_ok"] and c["gt_ok"] and c["post_ok"]
                                             and c["gt_tumour_outside_ix"] == 0 and c["post_outside_ix"] == 0)]
    if bad:
        sys.exit(f"SELF-CHECK FAILED for {len(bad)} cases: {bad[:10]} (see checks.json); stopping per protocol")
    np.savez(OUT / "features.npz", meta=np.concatenate(metas), X=np.concatenate(feats),
             meta_cols=np.array(["case_i", "fold", "region", "label", "n_all", "n_sampled"]), cols=np.array(COLS),
             case_ids=np.array([c for c, _ in cs]))
    print("ok", sum(len(m) for m in metas), "rows")


def auc_matrix(s, y, w, g, P):
    """A[p, q] = sum over positives i of p, negatives j of q of w_i w_j (1[s_i > s_j] + 0.5 1[s_i = s_j])."""
    A = np.zeros((P, P))
    sp, wp, gp = s[y], w[y], g[y]
    for q in np.unique(g[~y]):
        nq = (~y) & (g == q)
        o = np.argsort(s[nq])
        sq, cq = s[nq][o], np.concatenate([[0.0], np.cumsum(w[nq][o])])
        lo, hi = cq[np.searchsorted(sq, sp, "left")], cq[np.searchsorted(sq, sp, "right")]
        A[:, q] = np.bincount(gp, wp * (lo + 0.5 * (hi - lo)), minlength=P)
    return A


def boot_auc(A, Wp, Wn, M):
    """AUC of each patient-multiplicity row of M (row of ones = the point estimate)."""
    return ((M @ A) * M).sum(1) / ((M @ Wp) * (M @ Wn))


def crossfit(X, y, w, fold, learner):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = np.empty(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        wt = w[tr] / w[tr].mean()   # patient-equal, rescaled to mean 1 so LR's default C regularises as unweighted
        if learner == "lr":
            mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            mdl.fit(X[tr], y[tr], standardscaler__sample_weight=wt, logisticregression__sample_weight=wt)
            out[te] = mdl.decision_function(X[te])
        else:
            mdl = HistGradientBoostingClassifier(random_state=SEED).fit(X[tr], y[tr], sample_weight=wt)
            out[te] = mdl.predict_proba(X[te])[:, 1]
    return out


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def fit(learners=("lr", "hgb")):
    from sklearn.metrics import roc_auc_score
    d = np.load(OUT / "features.npz")
    meta, X = d["meta"], d["X"]
    res = {"note": "voxel-AUC estimates (held-out, patient-weighted), not challenge scores", "results": []}
    old = OUT / "results.json"
    if old.exists():   # rerun of one learner keeps the other
        res["results"] = [r for r in json.loads(old.read_text())["results"] if r["learner"] not in learners]
    for r, rname in REGIONS.items():
        for task, pos in TASKS.items():
            sel = (meta[:, 2] == r) & np.isin(meta[:, 3], (pos, 2))
            mt, Xs = meta[sel], X[sel]
            y = mt[:, 3] == pos
            w = 1.0 / mt[:, 5]                          # each (patient, tissue) has total mass 1
            pats, g = np.unique(mt[:, 0], return_inverse=True)
            P = len(pats)
            Wp, Wn = np.bincount(g[y], w[y], P), np.bincount(g[~y], w[~y], P)
            M = np.vstack([np.ones(P), np.random.default_rng(SEED).multinomial(P, np.full(P, 1 / P), NBOOT)])
            keep10 = mt[:, 4] >= 10                     # sensitivity: drop (patient, tissue) groups under 10 voxels
            g10 = g[keep10]
            Wp10 = np.bincount(g10[y[keep10]], w[keep10][y[keep10]], P)
            Wn10 = np.bincount(g10[~y[keep10]], w[keep10][~y[keep10]], P)
            counts = dict(patients=P, patients_pos=int((Wp > 0).sum()), patients_neg=int((Wn > 0).sum()),
                          voxels_pos=int(y.sum()), voxels_neg=int((~y).sum()),
                          patients_pos_ge10=int((Wp10 > 0).sum()), patients_neg_ge10=int((Wn10 > 0).sum()))
            for lr in learners:
                boots, boots10, auc = {}, {}, {}
                for name, cols in SETS.items():
                    s = crossfit(Xs[:, list(cols)], y, w, mt[:, 1], lr)
                    A = auc_matrix(s, y, w, g, P)
                    boots[name] = boot_auc(A, Wp, Wn, M)
                    sk = roc_auc_score(y, s, sample_weight=w)
                    assert abs(sk - boots[name][0]) < 1e-9, (sk, boots[name][0])
                    boots10[name] = boot_auc(auc_matrix(s[keep10], y[keep10], w[keep10], g10, P), Wp10, Wn10, M[:1])
                    auc[name] = dict(auc=float(boots[name][0]), ci=ci(boots[name][1:]), auc_ge10=float(boots10[name][0]))
                con = {}
                for cname, a, b in (("primary", "net+raw+rel", "net+raw"), ("control", "raw+rel", "raw"),
                                    ("net+raw_vs_net", "net+raw", "net")):
                    dlt = boots[a] - boots[b]
                    con[cname] = dict(a=a, b=b, delta=float(dlt[0]), ci=ci(dlt[1:]), delta_ge10=float(boots10[a][0] - boots10[b][0]))
                row = dict(region=rname, task=task, learner=lr, counts=counts, auc=auc, contrasts=con)
                res["results"].append(row)
                print(json.dumps(dict(region=rname, task=task, learner=lr, P=P, **{k: round(v["auc"], 4) for k, v in auc.items()},
                                      **{k: [round(v["delta"], 4), *np.round(v["ci"], 4)] for k, v in con.items()})), flush=True)
                old.write_text(json.dumps(res, indent=1))


def report():
    """Markdown tables of results.json (voxel-AUC estimates) -> stdout."""
    rs = json.loads((OUT / "results.json").read_text())["results"]
    f = lambda v: f"{v['auc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]"
    g = lambda v: f"{v['delta']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"
    print("| region | task | learner | " + " | ".join(SETS) + " |\n|" + "---|" * (3 + len(SETS)))
    for r in rs:
        print(f"| {r['region']} | {r['task']} | {r['learner']} | " + " | ".join(f(r["auc"][s]) for s in SETS) + " |")
    print("\n| region | task | learner | primary (net+raw+rel) - (net+raw) | control (raw+rel) - raw | (net+raw) - net | primary, >=10 vox groups |\n|---|---|---|---|---|---|---|")
    for r in rs:
        c = r["contrasts"]
        print(f"| {r['region']} | {r['task']} | {r['learner']} | {g(c['primary'])} | {g(c['control'])} | {g(c['net+raw_vs_net'])} | {c['primary']['delta_ge10']:+.4f} |")
    print("\n| region | task | patients | with positive tissue | with NET | voxels positive | voxels NET |\n|---|---|---|---|---|---|---|")
    for r in rs:
        if r["learner"] == "lr":
            c = r["counts"]
            print(f"| {r['region']} | {r['task']} | {c['patients']} | {c['patients_pos']} ({c['patients_pos_ge10']} with >=10) | {c['patients_neg']} | {c['voxels_pos']} | {c['voxels_neg']} |")


if __name__ == "__main__":
    {"extract": extract, "report": report, "fit": lambda: fit(tuple(sys.argv[2:]) or ("lr", "hgb"))}[sys.argv[1]]()
