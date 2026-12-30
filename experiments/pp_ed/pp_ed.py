"""ED piece rule, cross-fitted (CARD.md). usage (repo root, PYTHONPATH=$PWD:$PWD/Evals): python experiments/pp_ed/pp_ed.py [n_cases]"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import ndimage
from src.metrics.evaluate import CKPT_METRICS, REGIONS, checkpoint_score, instance_scores, rare_score
from src.pp_tune import B, apply_rule

BASE, S26 = "/home/bhargav/BraTS2025/cache_v2/base", np.ones((3, 3, 3), bool)
SIZES, THR = (0, 25, 50, 100, 200, 400, 800), tuple(np.round(np.arange(1, 10) / 10, 1))
PRE = {"wt": 200, "comp": {2: 100, 1: 100, 3: 50}, "vol": {}}   # D-019 without its ED step (ED runs last there too)


def load(f):
    z = np.load(f); shp = tuple(int(x) for x in z["shape"]); n = int(np.prod(shp)); ix = z["ix"]
    def full(v, dt):
        a = np.zeros(n, dt); a[ix] = v; return a.reshape(shp)
    p = z["p"].astype(np.float32); gt, raw, post, pe = full(z["gt"], np.uint8), full(z["raw"], np.uint8), full(z["post"], np.uint8), full(p[4] / p.sum(0), np.float32)
    nz = np.argwhere((gt > 0) | (raw > 0)); box = tuple(slice(max(a - 2, 0), min(b + 3, s)) for a, b, s in zip(nz.min(0), nz.max(0), shp))
    pre = apply_rule(raw[box], PRE).astype(np.uint8); lab, k = ndimage.label(pre == 4, S26)
    return gt[box], pre, lab, k, pe[box], post[box], tuple(float(s) for s in z["spacing"]), raw > 0, box


def feats(f):
    gt, pre, lab, k, pe, _, _, tum, box = load(f); cid = Path(f).stem; rows = []
    if k:
        from src.data.preprocess import load_case, normalize
        c = load_case(f"{BASE}/{cid}.pt"); mask = c["mask"].numpy(); im = normalize(c["image"].numpy().astype(np.float32), c["stats"], mask)
        im = np.asarray(im); out = mask & ~tum; ref = {ch: float(np.median(im[ch][out])) for ch in (1, 2)}; core = np.isin(pre, (1, 2, 3))
        for i in range(1, k + 1):
            m = lab == i; q = pe[m]
            rows.append([np.log(m.sum()), float(core[ndimage.binary_dilation(m, S26)].any()), q.max(), q.mean(),
                         float(np.median(im[2][box][m])) - ref[2], float(np.median(im[1][box][m])) - ref[1], float((gt[m] == 4).any()), float(m.sum())])
    return cid, rows


def score(job):
    f, keeps = job; gt, pre, lab, k, _, post, sp, _, _ = load(f); cache, out = {}, []
    for ks in keeps:
        if ks in cache:
            out.append(cache[ks]); continue
        a = pre.astype(np.int64)
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            if i not in ks:
                sl = tuple(slice(max(0, x.start - 1), x.stop + 1) for x in sl); B._relabel_to_neighbour(a, lab[sl] == i, sl, 4, S26)
        M = []
        for r, labs in REGIONS.items():
            pm = np.isin(a, labs); key = (r, np.packbits(pm).tobytes())   # an unchanged region mask is scored once
            if key not in cache:
                s = instance_scores(np.isin(gt, labs), pm, sp); cache[key] = [np.nan if s[m] is None else s[m] for m in CKPT_METRICS]
            M.append(cache[key])
        g, has = int((gt == 4).sum()), bool((a == 4).any())
        cache[ks] = (M, int(g == 0 and has), int(g > 10 and not has), bool(np.array_equal(a, post))); out.append(cache[ks])
    return Path(f).stem, out


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    t = time.time(); B.apply_recipe("b0"); fs = {Path(f).stem: f for f in sorted(glob.glob("experiments/probes3/runs/P0F*/maps/*.npz"))}
    if len(sys.argv) > 1:
        fs = dict(list(fs.items())[::259 // int(sys.argv[1])])
    fold = {c: int(f.split("P0F")[1][0]) for c, f in fs.items()}; ids = sorted(fs)
    with Pool(4) as pool:
        X = dict(pool.imap_unordered(feats, fs.values())); print(f"features {time.time()-t:.0f} s", flush=True)
        def model(tr):
            D = np.array([r for c in tr for r in X[c]]); return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(D[:, :6], D[:, 6])
        prob = lambda m, c: m.predict_proba(np.array(X[c])[:, :6])[:, 1] if X[c] else np.zeros(0)
        F = sorted(set(fold.values())); outer = {k: model([c for c in ids if fold[c] != k]) for k in F}
        inner = {(k, j): model([c for c in ids if fold[c] not in (k, j)]) for k in F for j in F if j != k}
        cands = [("size", s, tch) for s in SIZES for tch in (0, 1)]
        keep = lambda c, fn: frozenset(i + 1 for i, r in enumerate(X[c]) if fn(i, r))
        jobs = {}
        for c in ids:   # columns: 14 size rules, then per outer fold k the 9 thresholds
            L = [keep(c, lambda i, r: r[7] >= s and (r[1] or not tch)) for _, s, tch in cands]
            for k in F:
                q = prob(outer[k] if fold[c] == k else inner[k, fold[c]], c); L += [keep(c, lambda i, r: q[i] >= th) for th in THR]
            jobs[c] = L
        R = dict(pool.imap_unordered(score, [(fs[c], jobs[c]) for c in ids]))
    cur = cands.index(("size", 400, 0)); assert all(R[c][cur][3] for c in ids), "400 rule does not reproduce D-019"
    def sc(rows):
        m = np.nanmean(np.array([r[0] for r in rows], float), 0); d = {r: dict(zip(CKPT_METRICS, m[j])) for j, r in enumerate(REGIONS)}
        return checkpoint_score(d), rare_score(d), d["ED"]["global_dice"]
    arms = {"D-019": {c: R[c][cur] for c in ids}, "ED-1": {}, "ED-2": {}}; chosen = {}
    for a in ("ED-1", "ED-2"):
        for k in F:
            cols = range(14) if a == "ED-1" else range(14 + 9 * F.index(k), 23 + 9 * F.index(k)); tr = [c for c in ids if fold[c] != k]
            best = max(cols, key=lambda j: sc([R[c][j] for c in tr])[0]); chosen[f"{a} F{k}"] = str(cands[best] if a == "ED-1" else THR[(best - 14) % 9])
            arms[a] |= {c: R[c][best] for c in ids if fold[c] == k}
    boot = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids))); res = {"n": len(ids), "chosen": chosen, "arms": {}}
    import warnings; warnings.simplefilter("ignore")
    L0 = [arms["D-019"][c] for c in ids]; b0 = np.array([sc([L0[i] for i in ix]) for ix in boot])
    for a, d in arms.items():
        L = [d[c] for c in ids]; pt = np.array(sc(L)); dd = np.array([sc([L[i] for i in ix]) for ix in boot]) - b0; ci = np.percentile(dd, [2.5, 97.5], axis=0)
        res["arms"][a] = {"checkpoint": pt[0], "rare": pt[1], "ED_dice": pt[2], "ED_false_alarm_cases": sum(r[1] for r in L), "ED_missed_cases": sum(r[2] for r in L),
                          "diff_vs_D019": {n: [pt[j] - sc(L0)[j], *ci[:, j]] for j, n in enumerate(("checkpoint", "rare", "ED_dice"))}}
        print(a, json.dumps(res["arms"][a], default=lambda v: round(float(v), 4)), flush=True)
    print(chosen, f"{time.time()-t:.0f} s")
    if len(sys.argv) == 1:
        Path("experiments/pp_ed/results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
