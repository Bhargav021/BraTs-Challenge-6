"""Exploratory feasibility: per-patient cut from a 2-Gaussian mixture of the rare-vs-NET margin inside the patient's own predicted tumour.
Rule fixed before running: Ashman D > 2 means a second mode exists; amount = upper weight x tumour size; else 0. No tuning.
Voxel Dice before post-processing (same as audit A10), NOT the scorer: estimates only. Maps: experiments/probes2/probs/R1, R4 (C0 control, 39 val)."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

P = Path(sys.argv[1]); RUNS = ("R1", "R4"); T = {"ET": 1, "CC": 3, "ED": 4}


def em2(x, it=60):
    mu = np.percentile(x, [50, 95]).astype(np.float64); sd = np.full(2, x.std() + 1e-3); w = np.array([.9, .1])
    for _ in range(it):
        l = w * np.exp(-.5 * ((x[:, None] - mu) / sd) ** 2) / sd + 1e-300
        r = l / l.sum(1, keepdims=True); n = r.sum(0) + 1e-9
        w = n / len(x); mu = (r * x[:, None]).sum(0) / n; sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / n) + 1e-3
    if mu[0] > mu[1]: mu, sd, w = mu[::-1], sd[::-1], w[::-1]
    return mu, sd, w


def one(f):
    z = np.load(f); p = z["p"].astype(np.float32); gt = z["gt"]; lp = np.log(p.clip(1e-7)); am = p.argmax(0); tum = am > 0; o = {}
    for t, k in T.items():
        g = gt == k; G = int(g.sum()); q = p[k]; s = np.argsort(-q); d = 2 * np.cumsum(g[s]) / (np.arange(1, len(s) + 1) + G)
        at = lambda m: float(d[m - 1]) if m > 0 else 0.
        n_mix = 0
        if tum.sum() > 50:
            x = (lp[k] - lp[2])[tum]; mu, sd, w = em2(x)
            D = (mu[1] - mu[0]) / np.sqrt((sd[0] ** 2 + sd[1] ** 2) / 2)
            if D > 2: n_mix = int(round(w[1] * tum.sum()))
        o[t] = dict(G=G, argmax=float(2 * (g & (am == k)).sum() / max(1, G + (am == k).sum())), n_arg=int((am == k).sum()),
                    amount=at(int(round(q.sum()))), n_amt=int(round(q.sum())), mix=at(n_mix), n_mix=n_mix, oracle_cut=float(d.max()) if G else 0.)
    return f.parent.name, f.stem, o


if __name__ == "__main__":
    with Pool(4) as pool:
        R = {}
        for r, c, o in pool.imap_unordered(one, sorted(f for r in RUNS for f in (P / r).glob("*.npz"))): R.setdefault(r, {})[c] = o
    ids = sorted(R["R1"]); rng = np.random.default_rng(0)
    for t in T:
        have = [c for c in ids if R["R1"][c][t]["G"] > 10]; no = [c for c in ids if R["R1"][c][t]["G"] == 0]
        D = {m: np.array([np.mean([R[r][c][t][m] for r in RUNS]) for c in have]) for m in ("argmax", "amount", "mix", "oracle_cut")}
        B = rng.integers(0, len(have), (4000, len(have)))
        for m, v in D.items():
            x = (v - D["argmax"])[B].mean(1); nk = {"argmax": "n_arg", "amount": "n_amt", "mix": "n_mix", "oracle_cut": None}[m]
            fa = np.mean([sum(R[r][c][t][nk] > 50 for c in no) for r in RUNS]) if nk else float("nan")
            le = np.median([abs(np.log(max(R[r][c][t][nk], 1) / R[r][c][t]["G"])) for r in RUNS for c in have]) if nk else float("nan")
            print(f"{t} {m:10} dice {v.mean():.3f}  vs argmax {(v - D['argmax']).mean():+.3f} [{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]"
                  f"  FA>50vox {fa:.1f}/{len(no)}  med|log amount err| {le:.2f}  n={len(have)}")
