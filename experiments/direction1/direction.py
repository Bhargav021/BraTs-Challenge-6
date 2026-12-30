"""Direction check 1 (CARD.md). usage (repo root, PYTHONPATH=$PWD:$PWD/Evals): python experiments/direction1/direction.py [n_cases]"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob, hashlib, json, sys, time, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import ndimage
from src.metrics.evaluate import CKPT_METRICS, REGIONS, checkpoint_score, instance_scores, rare_score
from src.pp_tune import B, CURRENT, apply_rule

OUT, S26, RARE = Path(__file__).resolve().parent, np.ones((3, 3, 3), bool), (1, 3, 4)


def click_arm(lp, base, gt, tum, present, rng, mode):
    """lp: 5 x box log-probabilities with absent tissues removed; base: its argmax."""
    out = base.copy()
    for c in present:
        lab, _ = ndimage.label(gt == c, S26)
        big = lab == np.bincount(lab.ravel())[1:].argmax() + 1
        if mode == "random":
            v = np.argwhere(big); q = tuple(v[rng.integers(len(v))])
        else:
            q = np.unravel_index(ndimage.distance_transform_edt(np.pad(big, 1))[1:-1, 1:-1, 1:-1].argmax(), big.shape)
        if mode == "ball":
            g = np.ogrid[tuple(slice(0, n) for n in gt.shape)]
            out[(sum((a - b) ** 2 for a, b in zip(g, q)) <= 25) & tum] = c
            continue
        rest = np.delete(lp, c, axis=0).max(0)
        off = max(0.0, float(rest[q] - lp[c][q]) + 1.0)
        reg, _ = ndimage.label((lp[c] + off > rest) & tum, S26)
        if reg[q]:
            out[reg == reg[q]] = c
        else:
            out[q] = c      # click outside the predicted tumour: only that voxel
    return out


def one(f):
    z = np.load(f); cid = Path(f).stem; shp = tuple(int(x) for x in z["shape"]); n = int(np.prod(shp)); ix = z["ix"]
    def full(v, fill=0, dt=np.uint8):
        a = np.full(n, fill, dt); a[ix] = v; return a.reshape(shp)
    gt, raw = full(z["gt"]), full(z["raw"])
    nz = np.argwhere((gt > 0) | (raw > 0)); lo, hi = np.maximum(nz.min(0) - 2, 0), np.minimum(nz.max(0) + 3, shp)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    p = z["p"].astype(np.float32); p /= p.sum(0, keepdims=True)
    lp = np.stack([full(np.log(np.maximum(p[k], 1e-6)), 0.0 if k == 0 else np.log(1e-6), np.float32)[box] for k in range(5)])
    gt, raw = gt[box], raw[box]; tum = raw > 0; present = [c for c in RARE if (gt == c).sum() > 10]
    tl = lp.copy()
    for c in RARE:
        if c not in present:
            tl[c] = -50.0
    tags = np.where(tum, tl[1:].argmax(0) + 1, 0).astype(np.uint8)
    arms = {"P0": raw, "budget_name": np.where(tum & (gt > 0), gt, raw),
            "budget_outline": np.where(gt > 0, np.where(tum, raw, lp[1:].argmax(0) + 1), 0), "tags": tags}
    for nm, md in (("tags_click", "deep"), ("tags_rclick", "random"), ("tags_ball", "ball")):
        arms[nm] = click_arm(tl, tags, gt, tum, present, np.random.default_rng(zlib.crc32(cid.encode())), md)
    sp, cache, res = tuple(float(s) for s in z["spacing"]), {}, {}
    for a, m in arms.items():
        m = apply_rule(m, CURRENT); res[a] = {}
        for r, labs in REGIONS.items():
            pm = np.isin(m, labs); key = (r, hashlib.blake2b(np.packbits(pm).tobytes(), digest_size=16).digest())
            if key not in cache:
                s = instance_scores(np.isin(gt, labs), pm, sp); cache[key] = {k: s[k] for k in CKPT_METRICS}
            res[a][r] = cache[key]
        res[a]["fa"] = [int((gt == c).sum() == 0 and (m == c).any()) for c in RARE]
        res[a]["miss"] = [int((gt == c).sum() > 10 and not (m == c).any()) for c in RARE]
    return cid, res


def main():
    t = time.time(); fs = sorted(glob.glob("experiments/probes3/runs/P0F*/maps/*.npz"))[: int(sys.argv[1]) if len(sys.argv) > 1 else None]
    B.apply_recipe("b0")
    with Pool(4) as pool:
        R = dict(pool.imap_unordered(one, fs, chunksize=1))
    ids, arms = sorted(R), list(next(iter(R.values())))
    V = {a: np.array([[[np.nan if R[c][a][r][k] is None else R[c][a][r][k] for k in CKPT_METRICS] for r in REGIONS] for c in ids], float) for a in arms}
    def sc(a, i):
        m = np.nanmean(V[a][i], 0); d = {r: dict(zip(CKPT_METRICS, m[j])) for j, r in enumerate(REGIONS)}
        return checkpoint_score(d), rare_score(d), d
    al = np.arange(len(ids)); boot = np.random.default_rng(0).integers(0, len(ids), (1000, len(ids))); out = {"n": len(ids), "arms": {}, "diff": {}}
    for a in arms:
        ck, ra, d = sc(a, al)
        out["arms"][a] = {"checkpoint": ck, "rare": ra, "dice": {r: d[r]["global_dice"] for r in REGIONS},
                          "false_alarm_ET_CC_ED": np.sum([R[c][a]["fa"] for c in ids], 0).tolist(), "missed_ET_CC_ED": np.sum([R[c][a]["miss"] for c in ids], 0).tolist()}
        print(f"{a:15} ckpt {ck:.4f} rare {ra:.4f} | " + " ".join(f"{r} {d[r]['global_dice']:.3f}" for r in REGIONS), "| FA", out["arms"][a]["false_alarm_ET_CC_ED"], "miss", out["arms"][a]["missed_ET_CC_ED"], flush=True)
    import warnings; warnings.simplefilter("ignore")
    S = {a: np.array([sc(a, i)[:2] for i in boot]) for a in arms}
    for a, b in [(x, "P0") for x in arms[1:]] + [("tags_click", "tags"), ("tags_rclick", "tags"), ("tags_click", "tags_ball"), ("tags_rclick", "tags_ball")]:
        pt = np.subtract(sc(a, al)[:2], sc(b, al)[:2]); ci = np.percentile(S[a] - S[b], [2.5, 97.5], axis=0)
        out["diff"][f"{a} - {b}"] = {k: [pt[j], *ci[:, j]] for j, k in enumerate(("checkpoint", "rare"))}
        print(f"{a} - {b}: ckpt {pt[0]:+.4f} [{ci[0,0]:+.4f}, {ci[1,0]:+.4f}]  rare {pt[1]:+.4f} [{ci[0,1]:+.4f}, {ci[1,1]:+.4f}]", flush=True)
    if len(sys.argv) == 1:
        (OUT / "results.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
