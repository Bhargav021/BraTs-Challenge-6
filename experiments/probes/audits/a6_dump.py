"""Same voxels as G1 (centre patch, seed 0): hand-made cues the network could use. raw (4), tumour-relative (4: minus median,
over IQR inside the PREDICTED tumour), geometry from the prediction (depth in WT, distance to predicted ET, relative radius)."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import distance_transform_edt as edt
from src.infer import B
from src.pp_tune import CURRENT, apply_rule
S = Path("experiments/b0/selection_d018/sel"); C = Path("../cache_v2/base"); O = Path(sys.argv[1])

SPEC = {"cache": "v2", "in_ch": 4, "grad_idx": [], "clahe_mods": []}   # ep095 input: without it load_volume normalises the v18 way

def one(a):
    split, f = a
    torch.set_num_threads(1); B.apply_input_spec(SPEC, None)
    img, lbl, *_ = B.load_volume(str(next(C.rglob(f.stem + ".pt"))))
    pred = apply_rule(np.load(f)["pred_raw"], CURRENT); m = torch.from_numpy(pred > 0)
    x = B.centre_patch(img.float(), m, B.PATCH_SIZE); cp = lambda t: B.centre_patch(t[None], m, B.PATCH_SIZE)[0]
    lab, p = cp(lbl.long()), cp(torch.from_numpy(pred.astype(np.int64))).numpy()
    g = torch.Generator().manual_seed(0)
    idx = torch.cat([(v := torch.nonzero(lab == c))[torch.randperm(len(v), generator=g)[:100]] for c in range(1, 5)])
    ix = tuple(idx.T); w = p > 0; X = x.numpy()
    q = np.percentile(X[:, w], (25, 50, 75), axis=1) if w.any() else np.tile([[-1.], [0.], [1.]], (1, 4))
    raw = X[(slice(None), *ix)].T; rel = (raw - q[1]) / (q[2] - q[0] + 1e-3)
    n = tuple(i.numpy() for i in ix); dep = edt(w); r = dep.max() + 1e-6
    cen = np.argwhere(w).mean(0) if w.any() else np.full(3, 64.)
    det = edt(p != 1)[n] if (p == 1).any() else np.full(len(idx), 60.)
    geo = np.c_[dep[n], dep[n] / r, edt(~w)[n], np.minimum(det, 60), np.linalg.norm(idx.numpy() - cen, axis=1) / (w.sum() ** (1 / 3) + 1)]
    (O / split).mkdir(parents=True, exist_ok=True)
    np.savez(O / split / f.name, lab=lab[ix].numpy(), pred=p[n], raw=raw, rel=rel, geo=geo)

if __name__ == "__main__":
    jobs = [(s, f) for s, d in (("val", "ep095"), ("train", "train")) for f in sorted((S / d / "preds").glob("*.npz"))]
    with Pool(int(sys.argv[2])) as pool:
        for i, _ in enumerate(pool.imap_unordered(one, jobs)):
            if i % 50 == 0: print(i, flush=True)
