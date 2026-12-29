"""A10 part 2, exploratory: how exact must a per-patient amount be? n = true volume * exp(N(0, sigma)), top-n by p, C0 maps (R1, R4)."""
from pathlib import Path
import json
import numpy as np
P = Path(__file__).parents[1] / "probs"; T = {"ET": 1, "CC": 3, "ED": 4}; S = (0, .25, .5, .75, 1, 1.5)
eps = np.random.default_rng(0).normal(size=200); res = {t: [] for t in T}
for r in ("R1", "R4"):
    for f in sorted((P / r).glob("*.npz")):
        z = np.load(f); p = z["p"].astype(np.float32); gt = z["gt"]; raw = p.argmax(0)
        for t, k in T.items():
            g = gt == k; G = int(g.sum())
            if G <= 10: continue
            d = 2 * np.cumsum(g[np.argsort(-p[k])]) / (np.arange(1, len(g) + 1) + G); m = int((raw == k).sum())
            res[t].append([2 * (g & (raw == k)).sum() / (G + m)] + [d[np.clip(np.round(G * np.exp(s * eps)).astype(int), 1, len(d)) - 1].mean() for s in S] + [np.log((m + 1) / (G + 1))])
out = {}
for t, v in res.items():
    v = np.array(v); out[t] = {"argmax": v[:, 0].mean(), **{f"sigma{s}": x for s, x in zip(S, v[:, 1:-1].mean(0))}, "own_log_error_rms": float(np.sqrt((v[:, -1] ** 2).mean())), "own_log_error_medabs": float(np.median(abs(v[:, -1])))}
    print(t, {k: round(float(x), 3) for k, x in out[t].items()})
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=float))
