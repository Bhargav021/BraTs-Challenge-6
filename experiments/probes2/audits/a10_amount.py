"""A10, exploratory, after the verdicts: what is controlling the amount worth? Real val softmax maps of C0 (R1, R4) and B (R2, R5).

Dice of one tissue per case that has more than 10 voxels of it (voxel Dice before post-processing, NOT the scorer), and false-alarm cases.
argmax; amount=sum p (top-n by p, n = expected volume); half = Dice-optimal rule on the model's own p; oracle_n = n is the true volume;
oracle_cut = best n (upper bound for any per-patient cut); offset = argmax after the train-fitted B offsets of audit b2."""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
P = Path(__file__).parents[1] / "probs"
ARMS = {"C0": ("R1", "R4"), "B": ("R2", "R5")}; T = {"ET": 1, "CC": 3, "ED": 4}
OFF = np.array([0, -1.30, 0, -1.67, -0.41])
METH = ("argmax", "amount", "half", "oracle_n", "oracle_cut", "offset")

def one(f):
    z = np.load(f); p = z["p"].astype(np.float32); gt = z["gt"]; o = {}
    raw = p.argmax(0); adj = (np.log(p.clip(1e-7)) + (OFF[:, None] if f.parent.name in ARMS["B"] else 0)).argmax(0)
    for t, k in T.items():
        g = gt == k; G = int(g.sum()); q = p[k]; s = np.argsort(-q)
        tp = np.cumsum(g[s]); n = np.arange(1, len(s) + 1); e = 2 * np.cumsum(q[s], dtype=np.float64) / (n + q.sum(dtype=np.float64)); d = 2 * tp / (n + G)
        at = lambda m: (float(d[m - 1]), int(m)) if m > 0 else (0., 0)
        a = lambda y: (float(2 * (g & y).sum() / max(1, G + y.sum())), int(y.sum()))
        o[t] = {"G": G, "argmax": a(raw == k), "amount": at(int(round(q.sum()))), "half": at(int(e.argmax()) + 1), "oracle_n": at(G),
                "oracle_cut": at(int(d.argmax()) + 1) if G else (0., 0), "offset": a(adj == k), "soft": float(q.sum())}
    return f.parent.name, f.stem, o

if __name__ == "__main__":
    with Pool(3) as pool:
        R = {}
        for r, c, o in pool.imap_unordered(one, sorted(P.glob("R?/*.npz"))): R.setdefault(r, {})[c] = o
    ids = sorted(R["R1"]); rng = np.random.default_rng(0); out = {}
    for t in T:
        have = [c for c in ids if R["R1"][c][t]["G"] > 10]; no = [c for c in ids if R["R1"][c][t]["G"] == 0]
        D = {(a, m): np.array([np.mean([R[r][c][t][m][0] for r in rs]) for c in have]) for a, rs in ARMS.items() for m in METH}
        B = rng.integers(0, len(have), (4000, len(have))); ref = D["C0", "argmax"]
        for (a, m), v in D.items():
            x = (v - ref)[B].mean(1); fa = np.mean([sum(R[r][c][t][m][1] > 50 for c in no) for r in ARMS[a]])
            out[f"{t} {a} {m}"] = [float(v.mean()), *np.percentile(x, [2.5, 97.5]).tolist(), float(fa)]
            print(f"{t} {a:2} {m:10} dice {v.mean():.3f}  vs C0 argmax {(v - ref).mean():+.3f} [{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]  FA>50vox {fa:.1f}/{len(no)}  n={len(have)}")
        for a, rs in ARMS.items():
            l = np.array([[np.log((np.mean([R[r][c][t]["soft"] for r in rs]) + 1) / (R["R1"][c][t]["G"] + 1))] for c in have]); print("   soft/true volume, log ratio median, IQR:", a, np.round(np.percentile(l, [25, 50, 75]), 2))
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
