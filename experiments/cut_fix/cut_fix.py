"""Small cut fix, ET and CC names only (CARD.md). Run from the repo root: python experiments/cut_fix/cut_fix.py"""
import json, os, sys
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np, warnings; warnings.simplefilter('ignore')

NAMING = Path(__file__).resolve().parents[1] / "naming_diag"
sys.path.insert(0, str(NAMING))
from c_full import maps, D, L
from src.data.preprocess import load_case, normalize
from src.metrics.evaluate import CKPT_METRICS, REGIONS, checkpoint_score, rare_score, instance_scores
from src.pp_tune import B, CURRENT, apply_rule

PAIRS = [(0, 0), (-1.5, 0), (0, 4), (-1.5, 4)]  # (ET shift, CC brightness weight)


def rename(logp, raw, x, et_shift, cc_weight, rule):
    new = raw.copy()
    T = raw > 0
    if et_shift:  # at 0 keep P0's own names exactly (no float16 tie surprises)
        q = logp[1:].copy()
        q[0] += et_shift
        new[T] = q[:, T].argmax(0) + 1
    if cc_weight and rule is not None:
        m = logp[3] - logp[2]
        r = T & np.isin(new, (2, 3)) & (abs(m) < 5)
        direction, mid = map(np.asarray, rule)
        new[r] = np.where(m[r] + cc_weight * np.clip((x[r] - mid) @ direction, -10, 10) > 0, 3, 2)
    return new


def has_seed(logp, raw):
    """c_full.rule's "no CC seed" test: 20+ tumour voxels named NET/CC with margin > 2 towards each."""
    m = logp[3] - logp[2]
    d = (raw > 0) & np.isin(raw, (2, 3))
    return (d & (m > 2)).sum() >= 20 and (d & (m < -2)).sum() >= 20


def verdict(lower, false_alarms, change39):
    part1 = lower > 0 and all(a <= b for a, b in zip(false_alarms, (20, 43, 29)))  # ET, CC, ED
    return "PASS" if part1 and change39 >= 0 else "FAIL"


def score(a):
    """One patient, one network: per setting, strict scores per region and false-alarm flags (ET, CC, ED) after D-019."""
    net, k, cid, com, pairs = a
    if net == "P0":
        z, lp = maps(k, cid)
    else:
        z = np.load(f"experiments/probes2/probs/R1/{cid}.npz")
        p = z["p"].astype(np.float32)
        lp = np.log(np.clip(p / np.maximum(p.sum(0), 1e-12), 1e-7, None))
    raw, ix, shp = z["raw"], z["ix"].astype(np.int64), tuple(int(s) for s in z["shape"])
    T = raw > 0
    rule = com if has_seed(lp, raw) else None
    x = np.zeros((len(ix), 4), np.float32)
    if rule is not None:
        if net == "P0":
            x[T] = np.load(D / f"{cid}.npy")  # written by c_full.py rules
        else:
            cs = load_case(f"/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt")
            x[T] = np.asarray(normalize(cs["image"].numpy().reshape(4, -1)[:, ix[T]].astype(np.float32), cs["stats"], cs["mask"].numpy().reshape(-1)[ix[T]])).T

    def full(v):
        q = np.zeros(int(np.prod(shp)), np.uint8)
        q[ix] = v
        return q.reshape(shp)

    G = full(z["gt"])
    nz = np.argwhere((G > 0) | (full(raw) > 0))
    bx = tuple(slice(max(p - 2, 0), q + 3) for p, q in zip(nz.min(0), nz.max(0)))
    G, sp, cache, res = G[bx], tuple(float(s) for s in z["spacing"]), {}, []
    for pair in pairs:
        m = apply_rule(full(rename(lp, raw, x, *pair, rule))[bx], CURRENT)
        row = []
        for r, l in REGIONS.items():
            pm = np.isin(m, l)
            key = (r, hash(pm.tobytes()))
            if key not in cache:
                s = instance_scores(np.isin(G, l), pm, sp)
                cache[key] = [np.nan if s[q] is None else float(s[q]) for q in CKPT_METRICS]
            row.append(cache[key])
        res.append((row, [int(not (G == c).any() and (m == c).any()) for c in (1, 3, 4)]))
    return [r[0] for r in res], [r[1] for r in res], rule is not None


def sc(X, i):
    """(checkpoint score, rare_score) of patients i; X is (patients, regions, metrics)."""
    d = {g: dict(zip(CKPT_METRICS, q)) for g, q in zip(REGIONS, np.nanmean(X[i], 0))}
    return np.array([checkpoint_score(d), rare_score(d)])


def show(name, X, FA):
    al = np.arange(len(X))
    print(f"{name:22} ckpt/rare", np.round(sc(X, al), 4), "Dice", dict(zip(REGIONS, np.round(np.nanmean(X, 0)[:, 1], 3).tolist())), "FA ET CC ED", FA.sum(0))


if __name__ == "__main__":
    B.apply_recipe("b0")
    RU = json.load(open(NAMING / "c_rules.json"))  # (patient, fold, own brightness rule per tissue)
    fold = np.array([k for _, k, _ in RU])
    com = {k: [np.mean([o["3"][j] for _, q, o in RU if q != k and "3" in o], 0).tolist() for j in (0, 1)] for k in range(5)}
    n = len(RU)
    assert n == 259 and [(k, c) for c, k, _ in RU] == L

    with Pool(2) as pool:
        R = pool.map(score, [("P0", k, c, com[k], PAIRS) for c, k, _ in RU], chunksize=2)
        V = np.array([r[0] for r in R], float)
        F = np.array([r[1] for r in R])
        print("patients", n, "with a brightness rule", sum(r[2] for r in R))

        pick = [max(range(4), key=lambda j: sc(V[:, j], fold != k)[1]) for k in range(5)]
        print("picks per fold (ET shift, CC weight)", [PAIRS[j] for j in pick])
        X, FA = V[np.arange(n), np.array(pick)[fold]], F[np.arange(n), np.array(pick)[fold]]
        print("-- fixed settings (descriptive only)")
        for j, pair in enumerate(PAIRS):
            show(str(pair), V[:, j], F[:, j])
        print("-- primary: cross-fitted pick")
        show("cross-fitted", X, FA)
        al = np.arange(n)
        boot = np.random.default_rng(0).integers(0, n, (1000, n))
        q = np.array([sc(X, i) - sc(V[:, 0], i) for i in boot])
        lo, hi = np.percentile(q, [2.5, 97.5], 0)
        for j, name in enumerate(("ckpt", "rare")):
            print(f"{name} change {sc(X, al)[j] - sc(V[:, 0], al)[j]:+.4f}  95% [{lo[j]:+.4f}, {hi[j]:+.4f}]")
        print("per fold rare change", [round(float(sc(X, fold == k)[1] - sc(V[:, 0], fold == k)[1]), 4) for k in range(5)])

        frozen = max(range(4), key=pick.count)  # tie: first in PAIRS
        folds = {c: k for c, k, _ in RU}
        ids = sorted(p.stem for p in Path("experiments/probes2/probs/R1").glob("*.npz"))
        assert len(ids) == 39
        R = pool.map(score, [("R1", folds[c], c, com[folds[c]], [PAIRS[0], PAIRS[frozen]]) for c in ids], chunksize=2)

    V1, F1 = np.array([r[0] for r in R], float), np.array([r[1] for r in R])
    print("-- second network R1, 39 patients, frozen setting", PAIRS[frozen], "with a brightness rule", sum(r[2] for r in R))
    show("R1 as is", V1[:, 0], F1[:, 0])
    show("R1 frozen setting", V1[:, 1], F1[:, 1])
    d = sc(V1[:, 1], np.arange(39)) - sc(V1[:, 0], np.arange(39))
    print(f"R1 change ckpt {d[0]:+.4f} rare {d[1]:+.4f}")
    print(f"part 1 (259): rare lower bound {lo[1]:+.5f} > 0: {bool(lo[1] > 0)}; FA {FA.sum(0).tolist()} <= [20, 43, 29]: {bool((FA.sum(0) <= [20, 43, 29]).all())}")
    print(f"part 2 (39): rare change {d[1]:+.5f} >= 0: {bool(d[1] >= 0)}")
    print("VERDICT", verdict(lo[1], FA.sum(0), d[1]))
