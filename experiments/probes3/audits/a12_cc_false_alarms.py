"""A12 (exploratory, 2026-12-27). Exploratory: predicted CC components in the 259 P0 OOF maps (post labels). Is a false-alarm component separable from a true one by size / confidence?
Voxel-level estimates, NOT the scorer."""
import sys, glob
from multiprocessing import Pool
import numpy as np
from scipy import ndimage

S = np.ones((3, 3, 3), bool)


def one(f):
    z = np.load(f); shp = tuple(z["shape"]); ix = z["ix"]; p = z["p"].astype(np.float32); p /= p.sum(0, keepdims=True)
    post = np.zeros(np.prod(shp), np.uint8); post[ix] = z["post"]; gt = np.zeros(np.prod(shp), np.uint8); gt[ix] = z["gt"]
    pcc = np.zeros(np.prod(shp), np.float32); pcc[ix] = p[3]
    post, gt, pcc = post.reshape(shp), gt.reshape(shp), pcc.reshape(shp)
    lab, n = ndimage.label(post == 3, S); free = not (gt == 3).any(); out = []
    for i in range(1, n + 1):
        m = lab == i; under = np.bincount(gt[m], minlength=5)
        out.append(dict(case=f.split("/")[-1][:-4], free=free, vox=int(m.sum()), pmean=float(pcc[m].mean()), pmax=float(pcc[m].max()),
                        hit=bool(under[3] > 0), under=int(under.argmax()),
                        touch=bool(np.isin(post[ndimage.binary_dilation(m, S) & ~m], (1, 2, 4)).any())))
    return out


if __name__ == "__main__":
    fs = sorted(glob.glob(f"{sys.argv[1]}/P0F*/maps/*.npz"))
    with Pool(2) as pool:
        C = [c for r in pool.imap_unordered(one, fs, chunksize=4) for c in r]
    fa = [c for c in C if c["free"]]; tp = [c for c in C if c["hit"]]; fp_pos = [c for c in C if not c["free"] and not c["hit"]]
    q = lambda v: np.percentile(v, [10, 25, 50, 75, 90]).round(2).tolist()
    for name, g in (("FA comps in CC-free cases", fa), ("comps hitting true CC", tp), ("non-hit comps in CC cases", fp_pos)):
        print(f"{name:28} n={len(g):4}  vox {q([c['vox'] for c in g])}  pmean {q([c['pmean'] for c in g])}  pmax {q([c['pmax'] for c in g])}")
        print(f"{'':28} under-label share BG/ET/NET/CC/ED: {np.bincount([c['under'] for c in g], minlength=5) / max(1, len(g))}")
    fa_cases = {c["case"] for c in fa}; tp_cases = {c["case"] for c in tp}
    print(f"\nFA cases {len(fa_cases)}; cases with a true CC hit {len(tp_cases)}")
    for g, nm in ((fa, "FA"), (tp, "hit")): print(nm, "comps touching other predicted tumour:", np.mean([c["touch"] for c in g]).round(3))
    keep = lambda c: c["touch"]
    print("rule touch: FA cases", len({c["case"] for c in fa if keep(c)}), "/", len(fa_cases), " hit cases kept", len({c["case"] for c in tp if keep(c)}), "/", len(tp_cases))
    keep = lambda c: c["touch"] and c["vox"] >= 200
    print("rule touch & vox>=200: FA cases", len({c["case"] for c in fa if keep(c)}), "/", len(fa_cases), " hit cases kept", len({c["case"] for c in tp if keep(c)}), "/", len(tp_cases))
    for key, ths in (("vox", (50, 100, 200, 500, 1000, 2000)), ("pmean", (0.5, 0.6, 0.7, 0.8)), ("pmax", (0.6, 0.7, 0.8, 0.9, 0.95))):
        for t in ths:
            keep = lambda c: c[key] >= t
            fa_left = len({c["case"] for c in fa if keep(c)}); hit_left = len({c["case"] for c in tp if keep(c)})
            print(f"rule {key}>={t:<6} FA cases {fa_left:3}/{len(fa_cases)}  cases keeping a true CC hit {hit_left:3}/{len(tp_cases)}")
