"""A13b (exploratory, 2026-12-27): raw-argmax ED components in the 259 P0 OOF maps. True (overlaps GT ED) vs false; size, touching the predicted
tumour core (ET/NET/CC), max p. What would a size or adjacency rule keep? Case-level counts, voxel estimates, NOT the scorer."""
import sys, glob
from multiprocessing import Pool
import numpy as np
from scipy import ndimage

S = np.ones((3, 3, 3), bool)


def one(f):
    z = np.load(f); shp = tuple(z["shape"]); ix = z["ix"]; p = z["p"].astype(np.float32); p /= p.sum(0, keepdims=True)
    raw = np.zeros(np.prod(shp), np.uint8); raw[ix] = z["raw"]; gt = np.zeros(np.prod(shp), np.uint8); gt[ix] = z["gt"]
    pe = np.zeros(np.prod(shp), np.float32); pe[ix] = p[4]; raw, gt, pe = raw.reshape(shp), gt.reshape(shp), pe.reshape(shp)
    lab, n = ndimage.label(raw == 4, S); G = int((gt == 4).sum()); core = np.isin(raw, (1, 2, 3)); out = []
    for i in range(1, n + 1):
        m = lab == i
        out.append(dict(case=f.split("/")[-1][:-4], G=G, vox=int(m.sum()), hit=bool((gt[m] == 4).any()), pmax=float(pe[m].max()),
                        touch=bool(core[ndimage.binary_dilation(m, S) & ~m].any())))
    return out, f.split("/")[-1][:-4], G


if __name__ == "__main__":
    with Pool(2) as pool:
        R = list(pool.imap_unordered(one, sorted(glob.glob(f"{sys.argv[1]}/P0F*/maps/*.npz")), chunksize=4))
    C = [c for r in R for c in r[0]]; pos = {k for _, k, G in R if G > 10}; free = {k for _, k, G in R if G == 0}
    hit = [c for c in C if c["hit"] and c["case"] in pos]; fa = [c for c in C if c["case"] in free]
    q = lambda v: np.percentile(v, [10, 25, 50, 75, 90]).round(2).tolist()
    for nm, g in (("true ED comps", hit), ("FA comps (ED-free cases)", fa)):
        print(f"{nm:26} n={len(g):4} vox {q([c['vox'] for c in g])} touch core {np.mean([c['touch'] for c in g]):.3f} pmax {q([c['pmax'] for c in g])}")
    def rule(keep, name):
        k = [c for c in C if keep(c)]
        print(f"{name:34} ED-positive cases with a kept true comp {len({c['case'] for c in k if c['hit'] and c['case'] in pos}):3}/{len(pos)}"
              f"  ED-free cases with a kept FA {len({c['case'] for c in k if c['case'] in free}):3}/{len(free)}")
    rule(lambda c: True, "raw argmax (no rule)")
    for s in (100, 200, 400, 800): rule(lambda c, s=s: c["vox"] >= s, f"min size {s}")
    rule(lambda c: c["touch"], "touch core")
    for s in (50, 100, 200): rule(lambda c, s=s: c["touch"] and c["vox"] >= s, f"touch core & min size {s}")
