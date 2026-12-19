"""CPU proxy for the CLAHE training arms (ADR-001): does the CLAHE sidecar separate the classes better than the z-score
(class_auc, gate), and does CLAHE survive the gamma/bias augmentations (aug_invariance)? Reads cache v2, never writes it."""
import csv
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.stats import rankdata

import src.data.preprocess as pp

MIN_VOX = 50
# task: (modality, positive labels, negative labels | "ring")
TASKS = {"ED_vs_ring": ("t2f", (4,), "ring"), "ET_vs_NETCC": ("t1c", (1,), (2, 3)), "CC_vs_NET": ("t2w", (3,), (2,))}
ROWS = (("ED_vs_ring", "z"), ("ED_vs_ring", "clahe"), ("ET_vs_NETCC", "z"), ("ET_vs_NETCC", "clahe"), ("CC_vs_NET", "z"))


def auc(pos, neg):
    """P(pos > neg) + P(tie)/2 = Mann-Whitney U / (n1 n2), from average ranks."""
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ring(lab, mask):
    """3 voxels around the whole tumour (label > 0), inside the head mask."""
    wt = lab > 0
    return ndi.binary_dilation(wt, iterations=3) & ~wt & mask


def _case_auc(job):
    cid, variant, root, task, max_vox, seed = job
    mod, pos, neg = TASKS[task]
    root = Path(root)
    cp = root / "clahe" / f"{cid}.pt" if variant == "clahe" else None
    c = pp.load_case(root / "base" / f"{cid}.pt", cp)
    lab, mask = c["label"].numpy(), c["mask"].numpy()
    p = np.isin(lab, pos)
    n = ring(lab, mask) if neg == "ring" else np.isin(lab, neg)
    if min(p.sum(), n.sum()) < MIN_VOX:
        return (cid, None, None, None, None, None)
    if variant == "z":
        i = c["meta"]["modalities"].index(mod)
    else:  # sidecar channels follow the 4 base ones, in the sidecar's own order
        i = len(c["meta"]["modalities"]) + list(torch.load(cp, mmap=True, weights_only=False)["mods"]).index(mod)
    z = pp.normalize(c["image"][i:i + 1].numpy(), {k: v[i:i + 1] for k, v in c["stats"].items()}, mask)[0]
    rng = np.random.default_rng(seed)  # per case, so the draw does not depend on the worker count
    pick = lambda v: v if max_vox is None or len(v) <= max_vox else rng.choice(v, max_vox, replace=False)
    zp, zn = z[p], z[n]
    return cid, auc(zp, zn), zp, zn, pick(zp), pick(zn)  # all voxels (pooled_all) and the capped draw (pooled)


def class_auc(ids, variant, cache_root, task, max_vox=5000, seed=0, workers=1):
    """variant 'z': normalize of the base channel; 'clahe': normalize of the sidecar channel with the sidecar's own stats.
    -> dict(n, median / mean per-case AUC, pooled, pooled_all, per_case {id: auc}, skipped [ids]). A case counts only if both
    classes have >= MIN_VOX voxels. pooled: <= max_vox random voxels per class per case (None: no cap), one AUC over all of
    them; pooled_all: the same with every voxel. `pooled` moves with the cap, `pooled_all` and the per-case AUCs do not."""
    jobs = [(cid, variant, str(cache_root), task, max_vox, [seed, k]) for k, cid in enumerate(ids)]
    if workers > 1:  # spawn: this process has torch threads, fork after them can deadlock
        with multiprocessing.get_context("spawn").Pool(workers, torch.set_num_threads, (1,)) as pool:
            res = pool.map(_case_auc, jobs, chunksize=1)
    else:
        res = list(map(_case_auc, jobs))
    ok = [r for r in res if r[1] is not None]
    if not ok:
        raise ValueError(f"{task}: no case has >= {MIN_VOX} voxels in both classes")
    per = {r[0]: r[1] for r in ok}
    cat = lambda i: np.concatenate([r[i] for r in ok])
    return dict(n=len(ok), median=float(np.median(list(per.values()))), mean=float(np.mean(list(per.values()))), per_case=per,
                pooled=auc(cat(4), cat(5)), pooled_all=auc(cat(2), cat(3)), skipped=[r[0] for r in res if r[1] is None])


def proxy_rows(ids, cache_root, workers=6):
    """The five (task, variant) runs -> [dict(task, variant, n, median, mean, pooled, pooled_all, frac_clahe_better)].
    frac_clahe_better: share of cases whose clahe per-case AUC > the z one (clahe rows; nan on z rows)."""
    out, z = [], {}
    for task, v in ROWS:  # ROWS lists z before clahe for each task
        r = class_auc(ids, v, cache_root, task, workers=workers)
        z[task] = r["per_case"] if v == "z" else z[task]
        frac = np.mean([a > z[task][k] for k, a in r["per_case"].items()]) if v == "clahe" else np.nan
        out.append(dict(task=task, variant=v, n=r["n"], median=r["median"], mean=r["mean"], pooled=r["pooled"],
                        pooled_all=r["pooled_all"], frac_clahe_better=float(frac)))
    return out


def gate_verdict(d_median, d_pooled, thr=0.02):
    """clahe - z >= thr in both the median and the pooled AUC: 'pass'; in one only: 'pass (median-only)' / 'pass (pooled-only)';
    else 'dismiss'. A pooled-only pass is a cross-case effect (it moves with the voxel cap), not within-case separability."""
    m, p = d_median >= thr, d_pooled >= thr
    return "pass" if m and p else "pass (median-only)" if m else "pass (pooled-only)" if p else "dismiss"


def gate(rows, thr=0.02):
    """A2 (clahe t2f, ED_vs_ring) and A3 (clahe t1c, ET_vs_NETCC) pass if clahe - z >= thr in the median per-case OR the
    pooled AUC (cap 5000), else dismiss; the label says which branch. -> {arm: (gate_verdict, d_median, d_pooled)}."""
    r = {(x["task"], x["variant"]): x for x in rows}
    out = {}
    for arm, task in (("A2", "ED_vs_ring"), ("A3", "ET_vs_NETCC")):
        dm, dp = (r[task, "clahe"][k] - r[task, "z"][k] for k in ("median", "pooled"))
        out[arm] = (gate_verdict(dm, dp, thr), dm, dp)
    return out


def _gamma(g):
    def f(x):  # per channel: max * (x / max) ** g
        mx = x.max(axis=(1, 2, 3), keepdims=True)
        return mx * (np.clip(x, 0, None) / mx) ** g
    return f


AUGS = {"gamma0.7": _gamma(0.7), "gamma1.5": _gamma(1.5),
        "bias": lambda x: x * (1 + 0.2 * np.linspace(-1, 1, x.shape[1])[:, None, None])}  # ramp along axis 0, +-20 %


def ed_cases(ids, cache_root, n=5, min_vox=1000):
    """First n sorted ids whose cache label has more than min_vox ED voxels (from manifest.csv)."""
    with open(Path(cache_root) / "manifest.csv", newline="") as f:
        lc = {r["case_id"]: json.loads(r["label_counts"]) for r in csv.DictReader(f) if r["label_counts"]}
    return [c for c in sorted(ids) if lc.get(c, [0] * 5)[4] > min_vox][:n]


def aug_invariance(case_id, cache_root, raw_root, cfg, augs=AUGS):
    """Pearson corr inside the mask between CLAHE(aug(raw)) and CLAHE(raw), from the float64 raw cropped to the cache bbox,
    with the case's own norm stats. -> {aug: {mod: corr}} for the sidecar mods."""
    case = pp.load_case(Path(cache_root) / "base" / f"{case_id}.pt")
    raw = pp.load_raw(Path(raw_root) / case_id, cfg["modalities"])[0][(slice(None), *(slice(*b) for b in case["meta"]["bbox"]))]
    m = case["mask"].numpy()
    clahe = lambda x: pp.clahe_channels(case, cfg, x)["clahe"].numpy().astype(np.float64)
    ref = clahe(raw)
    out = {}
    for name, f in augs.items():
        y = clahe(f(raw))
        out[name] = {mod: float(np.corrcoef(y[j][m], ref[j][m])[0, 1]) for j, mod in enumerate(cfg["clahe"]["mods"])}
    return out


def invariance_rows(case_ids, cache_root, raw_root, cfg):
    """aug_invariance over the cases -> [dict(case_id, aug, mod, corr)]. Sequential: a case holds ~1.5 GB of float64."""
    return [dict(case_id=c, aug=a, mod=m, corr=r) for c in case_ids
            for a, d in aug_invariance(c, cache_root, raw_root, cfg).items() for m, r in d.items()]
