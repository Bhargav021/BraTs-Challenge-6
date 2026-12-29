"""C3, before the freeze: how often a neutral E (same quality as P0) fails each guardrail by chance.
Per fold two different real runs of F1-F8 in random order, 52 cases with replacement; pooled over 5 folds. Limit: only 39 distinct patients."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; rng = np.random.default_rng(0)
C = [json.loads((R / f"experiments/probes/runs/F{i}/scorecard.json").read_text())["cases"] for i in range(1, 9)]
ids = sorted(C[0]); v = lambda f: np.array([[np.nan if (x := f(c[i])) is None else x for i in ids] for c in C], float)
M = {r: v(lambda c, r=r: c[r]["global_dice"]) for r in ("WT", "TC", "ED")}
free = v(lambda c: not c["CC"]["gt_any"]); fa = v(lambda c: c["CC"]["pred_any"] and not c["CC"]["gt_any"])
print("CC-free val cases", int(free[0].sum()), "false-alarm cases per run", fa.sum(1))
out = {k: [] for k in ("WT", "TC", "ED", "FA")}
for _ in range(20000):
    a, b = zip(*[rng.choice(8, 2, replace=False) for _ in range(5)]); a, b = np.repeat(a, 52), np.repeat(b, 52); ix = rng.integers(0, 39, 260)
    for r in M: out[r].append(np.nanmean(M[r][a, ix]) - np.nanmean(M[r][b, ix]))
    out["FA"].append((fa[a, ix] - fa[b, ix]).sum())
out = {k: np.array(x) for k, x in out.items()}
fail = {"WT": out["WT"] < -.01, "TC": out["TC"] < -.01, "ED": out["ED"] < -.05, "FA": out["FA"] > 8}
for k in out: print(f"{k}: SD {out[k].std():.4f}  neutral E fails {fail[k].mean():.3f}")
print(f"any guardrail fails: {np.any(list(fail.values()), 0).mean():.3f}")
for lim in (8, 10, 12, 15, 18): print(f"CC limit +{lim}: neutral E fails {(out['FA'] > lim).mean():.3f}; caught if E truly adds 28 of 152 (arm B, round 2): {(out['FA'] + 28 > lim).mean():.3f}")
