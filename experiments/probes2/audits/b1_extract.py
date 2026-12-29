"""B1 data audit, step 1: per train case -> npz in OUT (component table, borders, sampled voxel features). Train ids only.
run: python experiments/probes2/audits/b1_extract.py OUT [n_cases]"""
import json, pickle, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
ROOT = Path(__file__).parents[3]; sys.path.insert(0, str(ROOT))
BASE = Path("/home/bhargav/BraTS2025/cache_v2/base")
S26 = np.ones((3, 3, 3)); PAD = 8; NS = 400


def ellipsoid_dice(p):
    """Dice of p with the second-moment ellipsoid of equal voxel volume (V lowest Mahalanobis voxels on the grid)."""
    c, cov = p.mean(0), np.cov(p.T) + np.eye(3) / 12
    lo, hi = p.min(0) - 6, p.max(0) + 7
    g = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
    m = np.einsum("ij,jk,ik->i", g - c, np.linalg.inv(cov), g - c)
    keep = g[np.argpartition(m, len(p) - 1)[:len(p)]]
    s = np.zeros(hi - lo, bool); s[tuple((p - lo).T)] = 1
    return float(s[tuple((keep - lo).T)].mean())


def shape(m):
    """m: bool box padded by >=1."""
    from skimage.measure import marching_cubes, mesh_surface_area
    p = np.argwhere(m); V = len(p)
    v, f, *_ = marching_cubes(ndi.gaussian_filter(m.astype(np.float32), .7), .5) if V > 200 else marching_cubes(m.astype(np.float32), .5)
    corners = (p[:, None] + np.array(np.meshgrid(*[[-.5, .5]] * 3)).reshape(3, -1).T[None]).reshape(-1, 3)
    ev = np.sort(np.linalg.eigvalsh(np.cov(p.T) + np.eye(3) / 12))
    # canonical 24^3 shape: centred, isotropically scaled to equal volume, no rotation
    k = (V / 2000) ** (1 / 3); g = (np.indices((24,) * 3).reshape(3, -1).T - 11.5) * k + p.mean(0)
    can = ndi.map_coordinates(m.astype(np.float32), g.T, order=1).reshape((24,) * 3)
    return dict(V=V, sph=float(np.pi ** (1 / 3) * (6 * V) ** (2 / 3) / mesh_surface_area(v, f)), bbox_fill=float(V / np.prod(np.ptp(p, 0) + 1)),
                hull_fill=float(V / ConvexHull(corners).volume), ell=ellipsoid_dice(p), elong=float(np.sqrt(ev[2] / ev[0])), can=can.astype(np.float16))


def faces(sel, lab):
    """6-neighbour face counts from sel to each label."""
    out = np.zeros(5, int)
    for ax in range(3):
        for d in (1, -1):
            nb = np.roll(lab, d, ax)
            out += np.bincount(nb[sel & (np.roll(sel, d, ax) == 0)], minlength=5)[:5]
    return out


def csf(z, head, wt):
    """Free-fluid proxy: T2-bright, dark on T1n/T1c/FLAIR, outside dilated tumour, eroded so partial volume is dropped."""
    out = head & ~ndi.binary_dilation(wt, iterations=5)
    med = [np.median(z[c][out]) for c in range(4)]
    m = out & (z[3] >= np.percentile(z[3][out], 95)) & (z[1] < med[1]) & (z[0] < med[0]) & (z[2] < med[2])
    e = ndi.binary_erosion(m)
    return (e if e.sum() >= 50 else m), m


def one(a):
    cid, out = a
    import torch; torch.set_num_threads(1)
    from skimage.segmentation import slic
    from src.data.preprocess import load_case, normalize
    c = load_case(BASE / f"{cid}.pt"); lab = c["label"].numpy(); wt = lab > 0; head = c["mask"].numpy()
    rng = np.random.default_rng(zlib.crc32(cid.encode()))
    r = dict(cid=cid, counts=np.bincount(lab.ravel(), minlength=5)[:5])
    if wt.sum() < 50: pickle.dump(r, open(f"{out}/{cid}.pkl", "wb")); return
    z = normalize(c["image"], c["stats"], c["mask"]).numpy()
    fl, fl0 = csf(z, head, wt)
    P = np.argwhere(fl); hb = np.array([[s.start, s.stop] for s in ndi.find_objects(head.astype(int))[0]])
    r["csf_n"], r["csf_n_raw"] = int(fl.sum()), int(fl0.sum())
    if len(P):
        v = z[:, fl]; r["csf"] = np.median(v, 1); r["csf_iqr"] = np.subtract(*np.percentile(v, [75, 25], 1))
        r["csf_pos"] = ((P - hb[:, 0]) / (hb[:, 1] - hb[:, 0]))[rng.integers(0, len(P), 300)]
        L, n = ndi.label(fl, S26); sz = np.bincount(L.ravel())[1:]; r["csf_big"] = sz.max() / sz.sum()
        h = P[:, 0] < np.median(P[:, 0]); r["csf_lr"] = np.median(v[:, h], 1) - np.median(v[:, ~h], 1)
        i = int(np.median(P[:, 2])); r["snap"] = (z[3][:, :, i].astype(np.float16), z[2][:, :, i].astype(np.float16), fl[:, :, i], lab[:, :, i])
    r["wt_med"] = np.median(z[:, wt], 1); r["wt_iqr"] = np.subtract(*np.percentile(z[:, wt], [75, 25], 1))
    if (lab == 2).any(): r["net_med"] = np.median(z[:, lab == 2], 1); r["net_iqr"] = np.subtract(*np.percentile(z[:, lab == 2], [75, 25], 1))
    b = ndi.find_objects(wt.astype(int))[0]; b = tuple(slice(max(0, s.start - PAD), min(n, s.stop + PAD)) for s, n in zip(b, lab.shape))
    lo = np.array([s.start for s in b]); z, lab, wt = z[(slice(None), *b)], lab[b], wt[b]
    lab = np.pad(lab, 1); wt = np.pad(wt, 1); z = np.pad(z, ((0, 0), *[(1, 1)] * 3), mode="edge"); lo = lo - 1
    dt = ndi.distance_transform_edt(wt); rad = (3 * wt.sum() / 4 / np.pi) ** (1 / 3); cw = np.argwhere(wt).mean(0)
    comps, cl = [], {}
    for k in (3, 2):
        L, n = ndi.label(lab == k, S26); sz = np.bincount(L.ravel()); cl[k] = L
        r[f"ncomp{k}"], r[f"ncomp50_{k}"] = n, int((sz[1:] >= 50).sum())
        for j in np.flatnonzero(sz >= 50):
            if j == 0: continue
            bb = tuple(slice(max(0, s.start - 3), s.stop + 3) for s in ndi.find_objects(L, max_label=j)[j - 1])
            m = L[bb] == j; s = shape(np.pad(m, 1)); fc = faces(np.pad(m, 1), np.pad(lab[bb], 1))
            sh = lambda d: ndi.binary_dilation(m, iterations=d)
            ring = sh(2) & ~m & wt[bb]; core = m
            p = np.argwhere(m) + [q.start for q in bb]
            s.update(cid=cid, lab=k, comp=int(j), faces=fc, depth=float(dt[tuple(p.T)].mean() / dt.max()), off=float(np.linalg.norm(p.mean(0) - cw) / rad),
                     headpos=((p.mean(0) + lo - hb[:, 0]) / (hb[:, 1] - hb[:, 0])), mean=z[(slice(None), *p.T)].mean(1), sd=z[(slice(None), *p.T)].std(1),
                     ring_ce=float((z[0] - z[1])[bb][ring].mean()) if ring.any() else np.nan, core_ce=float((z[0] - z[1])[bb][core].mean()))
            comps.append(s)
    r["comps"] = comps
    # sampled voxels: CC, NET (balanced later); means/stds restricted to the tumour mask, which a WT prediction gives at inference
    n3, n2 = int((lab == 3).sum()), int((lab == 2).sum())
    has = n3 >= 50 and n2 >= 50
    if n2 >= 50:
        w = wt.astype(np.float32); maps = {"z": z}
        for s in (3, 5, 9):
            den = ndi.uniform_filter(w, s); den[den < 1e-6] = 1
            mu = np.stack([ndi.uniform_filter(q * w, s) / den for q in z]); maps[f"m{s}"] = mu
            if s < 9: maps[f"s{s}"] = np.sqrt(np.clip(np.stack([ndi.uniform_filter(q * q * w, s) / den for q in z]) - mu ** 2, 0, None))
        for name, vol in (("sv200", 200), ("sv1000", 1000)):
            sp = slic(np.moveaxis(z, 0, -1), n_segments=max(2, int(wt.sum() / vol)), compactness=.1, mask=wt, channel_axis=-1, start_label=1, max_num_iter=5)
            cnt = np.maximum(np.bincount(sp.ravel()), 1); mm = np.stack([np.bincount(sp.ravel(), q.ravel()) / cnt for q in z]); maps[name] = mm[:, sp]
            if has:
                h3 = np.bincount(sp.ravel(), (lab == 3).ravel()) / cnt; tm = (lab == 3) | (lab == 2)
                r[name + "_ceiling"] = float(((h3[sp] > .5) & (lab == 3)).sum() * 2 / ((h3[sp] > .5).sum() + n3))
        idx, y = [], []
        for k in (3, 2):
            q = np.argwhere(lab == k)
            if len(q) >= 50: q = q[rng.choice(len(q), min(NS, len(q)), False)]; idx.append(q); y += [k == 3] * len(q)
        q = np.concatenate(idx); t = tuple(q.T)
        r["y"] = np.array(y); r["lid"] = np.where(r["y"], cl[3][t], 0)
        r["f"] = {k: v[(slice(None), *t)].T.astype(np.float32) for k, v in maps.items()}
        r["f"]["pos"] = np.c_[(q + lo - hb[:, 0]) / (hb[:, 1] - hb[:, 0]), ].astype(np.float32); r["f"]["depth"] = (dt[t] / dt.max())[:, None]
        r["f"]["off"] = (np.linalg.norm(q - cw, axis=1) / rad)[:, None]; r["xyz"] = q
    if has:
        g = np.stack([ndi.gaussian_gradient_magnitude(q, .7) for q in z]); st = ndi.generate_binary_structure(3, 1)
        d3, d2 = ndi.binary_dilation(lab == 3, st), ndi.binary_dilation(lab == 2, st)
        bd = ((lab == 3) & d2) | ((lab == 2) & d3); ni = ndi.binary_erosion(lab == 2, S26, iterations=2); ci = ndi.binary_erosion(lab == 3, S26, iterations=2)
        def other(k): return ((lab == k) & d2) | ((lab == 2) & ndi.binary_dilation(lab == k, st))
        sets = {"ccnet": bd, "net_in": ni, "cc_in": ci, "etnet": other(1), "ednet": other(4)}
        r["grad"] = {k: g[:, m][:, rng.choice(int(m.sum()), min(1500, int(m.sum())), False)].T.astype(np.float32) for k, m in sets.items() if m.sum() >= 30}
        # contrast across the border: CC voxels 1-3 deep vs NET voxels 1-3 away, and the same between two halves of NET
        a3 = (lab == 3) & (ndi.distance_transform_edt(~(lab == 2)) <= 3); a2 = (lab == 2) & (ndi.distance_transform_edt(~(lab == 3)) <= 3)
        if a3.sum() > 20 and a2.sum() > 20: r["step"] = z[:, a3].mean(1) - z[:, a2].mean(1); r["net_sd"] = z[:, lab == 2].std(1)
        # within-cyst spatial correlation: product-moment pairs at lags, largest component
        L = cl[3]; j = np.bincount(L.ravel())[1:].argmax() + 1; m = L == j; zz = z - z[:, m].mean(1)[:, None, None, None]; ac = []
        for d in (1, 2, 3, 4, 6, 8, 12):
            num, cnt = np.zeros(4), 0
            for ax in range(3):
                A = [slice(None)] * 3; B = [slice(None)] * 3; A[ax] = slice(d, None); B[ax] = slice(None, -d); A, B = tuple(A), tuple(B)
                if m.shape[ax] <= d: continue
                pm = m[A] & m[B]; num += np.array([(q[A] * q[B])[pm].sum() for q in zz]); cnt += int(pm.sum())
            ac.append(np.r_[num / max(cnt, 1), cnt])
        r["acov"] = np.array(ac); r["var_in"] = z[:, m].var(1); r["big_V"] = int(m.sum())
    pickle.dump(r, open(f"{out}/{cid}.pkl", "wb"))


if __name__ == "__main__":
    ball = np.sum((np.indices((25,) * 3) - 12) ** 2, 0) <= 81
    s = shape(ball); print("ball check", {k: round(v, 3) for k, v in s.items() if k != "can"}); assert s["ell"] > .98 and s["sph"] > .95
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    sp = json.loads((ROOT / "configs/splits.json").read_text()); ids = sorted(sp["train_ids"]); assert len(ids) == 220 and not set(ids) & set(sp["val_ids"])
    ids = [i for i in ids if not (out / f"{i}.pkl").exists()][:int(sys.argv[2]) if len(sys.argv) > 2 else None]
    with Pool(2, maxtasksperchild=20) as p:
        for n, _ in enumerate(p.imap_unordered(one, [(i, str(out)) for i in ids])): pass
    print("done", len(ids))
