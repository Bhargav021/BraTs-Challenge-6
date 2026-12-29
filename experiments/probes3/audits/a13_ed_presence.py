"""A13 (exploratory, 2026-12-27): ED presence in the 259 P0 OOF maps. For ED-positive cases with no ED predicted after post-processing (missed),
and ED-free cases with ED predicted (false alarm): did post-processing delete ED, how big is the true ED, where does it lie, how much ED probability
does the network give it? Voxel-level estimates on the maps, NOT the scorer. Presence = any voxel of the label (scorer also uses 10-voxel specks)."""
import sys, glob
from multiprocessing import Pool
import numpy as np

ED = 4


def one(f):
    z = np.load(f); p = z["p"].astype(np.float32); p /= p.sum(0, keepdims=True); gt, raw, post = z["gt"], z["raw"], z["post"]
    g = gt == ED; dist = np.linalg.norm  # noqa
    return dict(case=f.split("/")[-1][:-4], G=int(g.sum()), raw=int((raw == ED).sum()), post=int((post == ED).sum()),
                soft=float(p[ED].sum()), pmax_in=float(p[ED][g].max()) if g.any() else 0.0, pmax_all=float(p[ED].max()),
                under=np.bincount(raw[g], minlength=5).tolist(), tumour=int((gt > 0).sum()))


if __name__ == "__main__":
    with Pool(2) as pool:
        C = list(pool.imap_unordered(one, sorted(glob.glob(f"{sys.argv[1]}/P0F*/maps/*.npz")), chunksize=4))
    pos = [c for c in C if c["G"] > 10]; free = [c for c in C if c["G"] == 0]
    miss = [c for c in pos if c["post"] == 0]; found = [c for c in pos if c["post"] > 0]; fa = [c for c in free if c["post"] > 0]
    q = lambda v: np.percentile(v, [10, 25, 50, 75, 90]).round(3).tolist() if len(v) else []
    print(f"ED-positive (>10 vox) {len(pos)}, missed after post {len(miss)}, found {len(found)}; ED-free {len(free)}, false alarm after post {len(fa)}")
    print(f"missed: ED in raw argmax but removed by post-processing: {sum(c['raw'] > 0 for c in miss)}/{len(miss)}; raw ED voxels {q([c['raw'] for c in miss if c['raw']])}")
    print(f"false alarms present in raw: {len([c for c in free if c['raw'] > 0])}/{len(free)} (post keeps {len(fa)})")
    for nm, g in (("missed", miss), ("found", found)):
        print(f"{nm:7} GT ED voxels {q([c['G'] for c in g])}  ED share of tumour {q([c['G'] / c['tumour'] for c in g])}")
        print(f"{nm:7} soft ED volume / GT {q([c['soft'] / c['G'] for c in g])}  max p_ED inside GT ED {q([c['pmax_in'] for c in g])}")
        u = np.sum([c["under"] for c in g], 0); print(f"{nm:7} raw label of GT ED voxels BG/ET/NET/CC/ED: {(u / u.sum()).round(3)}")
    print(f"ED-free  max p_ED anywhere: FA cases {q([c['pmax_all'] for c in fa])}  clean cases {q([c['pmax_all'] for c in free if c['post'] == 0])}")
    print(f"missed   max p_ED anywhere {q([c['pmax_all'] for c in miss])}; soft ED volume missed {q([c['soft'] for c in miss])} vs ED-free clean {q([c['soft'] for c in free if c['post'] == 0])}")
    for t in (0.3, 0.5, 0.7, 0.9):
        print(f"presence if max p_ED >= {t}: missed recovered {sum(c['pmax_all'] >= t for c in miss)}/{len(miss)}, ED-free flagged {sum(c['pmax_all'] >= t for c in free)}/{len(free)}")
