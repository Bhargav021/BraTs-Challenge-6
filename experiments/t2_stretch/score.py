"""Strict scores of P0 against P0 plus the stretch differences (CARD.md). No network. Run from the repo root: python experiments/t2_stretch/score.py"""
import json, os, sys
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np, warnings; warnings.simplefilter('ignore')

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cut_fix"))
from cut_fix import sc, show
from c_full import maps, L
from src.metrics.evaluate import CKPT_METRICS, REGIONS, instance_scores
from src.pp_tune import B, CURRENT, apply_rule
sys.path.insert(0, str(HERE))  # must be ahead of naming_diag, which has its own stretch.py (the pilot, runs on import)
from stretch import rename


def verdict(lower259, change209, false_alarms):
    ok = lower259 > 0 and change209 > 0 and all(a <= b for a, b in zip(false_alarms, (20, 45, 31)))  # ET, CC, ED
    return "PASS" if ok else "FAIL"


def score(a):
    """One patient: [P0, stretched] strict scores per region and false-alarm flags (ET, CC, ED) after D-019."""
    k, cid = a
    z, lp = maps(k, cid)
    raw, ix, shp = z["raw"], z["ix"].astype(np.int64), tuple(int(s) for s in z["shape"])
    d = np.load(HERE / f"delta/{cid}.npz")["d"].astype(np.float32)
    assert d.shape == (4, (raw > 0).sum()), f"{cid}: difference does not match P0's tumour"

    def full(v):
        q = np.zeros(int(np.prod(shp)), np.uint8)
        q[ix] = v
        return q.reshape(shp)

    G = full(z["gt"])
    nz = np.argwhere((G > 0) | (full(raw) > 0))
    bx = tuple(slice(max(p - 2, 0), q + 3) for p, q in zip(nz.min(0), nz.max(0)))
    G, sp, rows, fa = G[bx], tuple(float(s) for s in z["spacing"]), [], []
    for names in (raw, rename(lp, raw, d)):
        m = apply_rule(full(names)[bx], CURRENT)
        scores = [instance_scores(np.isin(G, l), np.isin(m, l), sp) for l in REGIONS.values()]
        rows.append([[np.nan if s[q] is None else float(s[q]) for q in CKPT_METRICS] for s in scores])
        fa.append([int(not (G == c).any() and (m == c).any()) for c in (1, 3, 4)])
    return rows, fa


def report(name, V, FA, i):
    """Paired change of the patients i, with a case bootstrap (1000, seed 0). Returns the rare_score (change, lower bound)."""
    ed, dice = list(REGIONS).index("ED"), CKPT_METRICS.index("global_dice")

    def change(j):
        d = sc(V[:, 1], j) - sc(V[:, 0], j)
        return [d[0], d[1], np.nanmean(V[j, 1, ed, dice]) - np.nanmean(V[j, 0, ed, dice])]

    print(f"== {name} ({len(i)} patients)")
    for n, label in enumerate(("P0", "stretched")):
        show(label, V[i, n], FA[i, n])
    boot = np.random.default_rng(0).integers(0, len(i), (1000, len(i)))
    d, (lo, hi) = change(i), np.percentile([change(i[b]) for b in boot], [2.5, 97.5], 0)
    for n, label in enumerate(("checkpoint score", "rare_score", "ED Dice")):
        print(f"{label} change {d[n]:+.4f}  95% [{lo[n]:+.4f}, {hi[n]:+.4f}]")
    return d[1], lo[1]


def main():
    missing = [c for _, c in L if not (HERE / f"delta/{c}.npz").exists()]
    if len(L) != 259 or missing:
        sys.exit(f"need all 259 difference files, {len(missing)} missing: run stretch.py first")
    B.apply_recipe("b0")
    pilot = {json.loads(l)["id"] for l in open(HERE.parent / "naming_diag/stretch.jsonl")}
    assert len(pilot) == 50 and pilot <= {c for _, c in L}
    with Pool(3) as pool:
        R = pool.map(score, L, chunksize=2)
    V, FA = np.array([r[0] for r in R], float), np.array([r[1] for r in R])
    al, rest = np.arange(len(L)), np.array([n for n, (_, c) in enumerate(L) if c not in pilot])
    fold = np.array([k for k, _ in L])
    _, lower = report("all", V, FA, al)
    change209, _ = report("not in the pilot", V, FA, rest)
    for j, name in enumerate(("checkpoint score", "rare_score")):
        print(f"per fold {name} change", [round(float(sc(V[:, 1], fold == k)[j] - sc(V[:, 0], fold == k)[j]), 4) for k in range(5)])
    false_alarms = FA[:, 1].sum(0).tolist()
    print(f"rare lower bound (259) {lower:+.5f} > 0; rare change (209) {change209:+.5f} > 0; false alarms {false_alarms} <= [20, 45, 31]")
    print("VERDICT", verdict(lower, change209, false_alarms))


if __name__ == "__main__":
    main()
