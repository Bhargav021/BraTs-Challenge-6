"""Paired per-case comparison of two evaluate.py scorecards, plus voxel confusion of run B.

usage: python -I src/metrics/paired.py <scorecard_A.json> <scorecard_B.json> <pred_dir_B>
Both scorecards must cover the same cases (same split). Diff = B - A per case (lesion-wise
Dice and NSD per region), bootstrap 95% CI and sign-flip permutation p (10k draws, seed 0).
Twelve tests per call: use p < 0.004 (Bonferroni 0.05/12) before calling a difference real.
Confusion: where each GT class's voxels go in B's pred_raw.
"""
import json, sys, glob
import numpy as np

a, b = (json.load(open(p)) for p in sys.argv[1:3])
rng = np.random.default_rng(0)
print("region  A_mean  B_mean  diff  CI95            p_perm  B>A  B<A  ties  n")
for m, r in [(m, r) for m in ("dice", "nsd") for r in ("ET", "NET", "CC", "ED", "TC", "WT")]:
    ids = sorted(set(a["cases"]) & set(b["cases"]))
    d = np.array([b["cases"][i][r][m] - a["cases"][i][r][m] for i in ids])
    boot = rng.choice(d, (10000, len(d))).mean(1)
    flips = rng.choice([-1, 1], (10000, len(d))) * np.abs(d)
    p = (np.abs(flips.mean(1)) >= abs(d.mean()) - 1e-12).mean()
    am = np.mean([a["cases"][i][r][m] for i in ids]); bm = np.mean([b["cases"][i][r][m] for i in ids])
    print(f"{m:4} {r:6} {am:6.3f}  {bm:6.3f}  {d.mean():+.3f} [{np.percentile(boot,2.5):+.3f},{np.percentile(boot,97.5):+.3f}]"
          f"  {p:.4f}  {(d>0).sum():3}  {(d<0).sum():3}  {(d==0).sum():4}  {len(d)}")

# where do GT voxels of each class go (training layout, pred_raw)
conf = np.zeros((5, 5), np.int64)
for f in sorted(glob.glob(sys.argv[3] + "/*.npz")):
    z = np.load(f, allow_pickle=False)
    g, p = z["gt"].ravel(), z["pred_raw"].ravel()
    m = g > 0
    conf += np.bincount(g[m] * 5 + p[m], minlength=25).reshape(5, 5)
names = ("BG", "ET", "NET", "CC", "ED")
print("\nGT class -> predicted share (pred_raw, voxels)")
for k in range(1, 5):
    row = conf[k] / max(conf[k].sum(), 1)
    print(f"{names[k]:4}", "  ".join(f"{names[j]} {row[j]:.2f}" for j in range(5)), f"  n={conf[k].sum()}")
