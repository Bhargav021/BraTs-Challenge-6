"""Follow-up to direction.py, written AFTER seeing its result (exploratory): does the checklist gain survive a reader who makes mistakes,
and does it help patients who have the tissue, or only remove false alarms? usage: python experiments/direction1/tags_noise.py <shard> <n>|report"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob, json, sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from src.metrics.evaluate import CKPT_METRICS, REGIONS, checkpoint_score, instance_scores, rare_score
from src.pp_tune import B, CURRENT, apply_rule
OUT, RARE = Path(__file__).resolve().parent, (1, 3, 4)


def one(f):
    z = np.load(f); shp = tuple(int(x) for x in z["shape"]); n = int(np.prod(shp)); ix = z["ix"]
    def full(v, dt):
        a = np.zeros(n, dt); a[ix] = v; return a.reshape(shp)
    gt, raw = full(z["gt"], np.uint8), full(z["raw"], np.uint8); nz = np.argwhere((gt > 0) | (raw > 0))
    box = tuple(slice(max(a - 2, 0), min(b + 3, s)) for a, b, s in zip(nz.min(0), nz.max(0), shp))
    p = z["p"].astype(np.float32); p = np.stack([full(p[k], np.float32)[box] for k in range(1, 5)]); gt, raw = gt[box], raw[box]
    sp, cache, res = tuple(float(s) for s in z["spacing"]), {}, {}
    for t in [None, *product((0, 1), repeat=3)]:
        q = p.copy()
        for c, on in zip(RARE, t or (1, 1, 1)):
            if not on: q[c - 1] = -1
        m = apply_rule(raw if t is None else np.where(raw > 0, q.argmax(0) + 1, 0).astype(np.uint8), CURRENT); M = []
        for r, labs in REGIONS.items():
            pm = np.isin(m, labs); key = (r, np.packbits(pm).tobytes())
            if key not in cache:
                s = instance_scores(np.isin(gt, labs), pm, sp); cache[key] = [None if s[k] is None else float(s[k]) for k in CKPT_METRICS]
            M.append(cache[key])
        res["P0" if t is None else "".join(map(str, t))] = {"m": M, "fa": [int((gt == c).sum() == 0 and (m == c).any()) for c in RARE]}
    return Path(f).stem, {"true": [int((gt == c).sum() > 10) for c in RARE], "any": [int((gt == c).any()) for c in RARE], "s": res}


def report():
    R = {}
    for f in OUT.glob("tags_shard*.json"): R |= json.loads(f.read_text())
    ids = sorted(R); T = np.array([R[c]["true"] for c in ids]); print("n", len(ids)); keys = ["P0"] + ["".join(map(str, t)) for t in product((0, 1), repeat=3)]
    V = {k: np.array([[[np.nan if v is None else v for v in r] for r in R[c]["s"][k]["m"]] for c in ids], float) for k in keys}
    FA = {k: np.array([R[c]["s"][k]["fa"] for c in ids]) for k in keys}; A = np.stack([V[k] for k in keys]); G = np.stack([FA[k] for k in keys])
    def sc(X):
        m = np.nanmean(X, 0); d = {r: dict(zip(CKPT_METRICS, m[j])) for j, r in enumerate(REGIONS)}; return np.array([checkpoint_score(d), rare_score(d)])
    al = np.arange(len(ids)); w = np.array([4, 2, 1]); base = sc(V["P0"]); out = {}
    print("P0", base.round(4)); rng = np.random.default_rng(0)
    for e in (0, .05, .1, .2, .3):
        d, fa = [], []
        for _ in range(400 if e else 400):     # each draw: new reader mistakes and a new patient resample
            k = 1 + (np.where(rng.random(T.shape) < e, 1 - T, T) * w).sum(1); i = rng.integers(len(ids), size=len(ids))
            d.append([*(sc(A[k, al]) - base), *(sc(A[k[i], i]) - sc(V["P0"][i]))]); fa.append(G[k, al].sum(0))
        d = np.array(d); ci = np.percentile(d[:, 2:], [2.5, 97.5], 0); out[e] = {"ckpt": [d[:, 0].mean(), *ci[:, 0]], "rare": [d[:, 1].mean(), *ci[:, 1]], "FA": np.mean(fa, 0).tolist()}
        print(f"error {e:.0%}: ckpt {d[:,0].mean():+.4f} [{ci[0,0]:+.4f}, {ci[1,0]:+.4f}] rare {d[:,1].mean():+.4f} [{ci[0,1]:+.4f}, {ci[1,1]:+.4f}] FA ET/CC/ED {np.mean(fa,0).round(1)}")
    k = 1 + (T * w).sum(1); gd = CKPT_METRICS.index("global_dice")
    for j, (r, c) in enumerate(zip(("ET", "CC", "ED"), RARE)):
        i = T[:, j] == 1; ri = list(REGIONS).index(r); a, b = A[k, al][i, ri, gd], V["P0"][i, ri, gd]
        print(f"{r} patients WITH the tissue n={i.sum()}: Dice P0 {np.nanmean(b):.3f} checklist {np.nanmean(a):.3f}")
    (OUT / "tags_noise.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "report": report()
    else:
        B.apply_recipe("b0"); s, n = int(sys.argv[1]), int(sys.argv[2]); fs = sorted(glob.glob("experiments/probes3/runs/P0F*/maps/*.npz"))[s::n]
        with Pool(4) as p: (OUT / f"tags_shard{s}.json").write_text(json.dumps(dict(p.imap_unordered(one, fs))))
