"""Paired per-case comparison of two evaluate.py scorecards, plus voxel confusion of run B.

usage: python -I src/metrics/paired.py <scorecard_A.json> <scorecard_B.json> <pred_dir_B>
Both scorecards must cover the same cases (same split) and use the same rules (D-016: never compare a strict
scorecard with a 2025 one). Diff = B - A per case, bootstrap 95% CI and sign-flip permutation p (10k draws, seed 0).
- strict (default scorecard.json): F1, global Dice, global NSD on cases scored in both (both-empty is not scored;
  cases scored in only one run are presence flips, counted apart). Mechanism table: TP, FP (specks), missed (specks),
  fragmented lesions, presence FP/FN, A -> B. Eighteen tests: use p < 0.0028 (0.05/18).
- brats2025 (scorecard_brats2025.json): lesion Dice and NSD; Explain splits each region's mean Dice change by
  mechanism (absent-class FP, present-class FP, matched-lesion Dice, changed GT lesion set). Twelve tests: p < 0.004.
A score change with no matching mechanism is not a result.
Confusion: where each GT class's voxels go in B's pred_raw.
"""
import json, sys, glob
import numpy as np


def explain(a: dict, b: dict, r: str) -> dict:
    """Mean change of region r's lesion Dice (B - A), split into buckets that sum to it:
    absent_fp   cases with no kept GT lesion: the score is 1 or 0 by whether B/A emit an FP group;
    present_fp  cases with GT lesions: change from the FP count alone, at B's matched-lesion Dice;
    lesion_dice cases with GT lesions: change from matched-lesion Dice, at A's FP count;
    gt_set      the kept GT lesions differ (scorer or label change): whole case change."""
    ids = sorted(set(a["cases"]) & set(b["cases"]))
    out = dict.fromkeys(("absent_fp", "present_fp", "lesion_dice", "gt_set"), 0.0)
    for i in ids:
        ca, cb = a["cases"][i][r], b["cases"][i][r]
        if ca["n_gt"] != cb["n_gt"]:
            out["gt_set"] += cb["dice"] - ca["dice"]
        elif ca["n_gt"] == 0:
            out["absent_fp"] += cb["dice"] - ca["dice"]
        else:
            sa, sb = (sum(l["dice"] for l in c["lesions"]) for c in (ca, cb))
            n = ca["n_gt"]
            out["present_fp"] += sb / (n + cb["n_fp"]) - sb / (n + ca["n_fp"])
            out["lesion_dice"] += sb / (n + ca["n_fp"]) - sa / (n + ca["n_fp"])
    return {k: v / len(ids) for k, v in out.items()}


REGIONS = ("ET", "NET", "CC", "ED", "TC", "WT")


def _ckpt(cases: list) -> "float | None":
    """evaluate.checkpoint_score of a list of strict per-case dicts (region means skip not-scored cases)."""
    from src.metrics.evaluate import CKPT_METRICS, checkpoint_score
    means = {}
    for r in REGIONS:
        means[r] = {}
        for k in CKPT_METRICS:
            v = [c[r][k] for c in cases if c[r][k] is not None]
            means[r][k] = float(np.mean(v)) if v else None
    return checkpoint_score(means)


def _strict_counts(sc: dict, r: str) -> dict:
    v = sc["regions"][r]
    return {"TP": v["n_tp"], "FP": v["n_fp"], "FP specks": v["n_fp_speck"], "missed": v["n_fn"],
            "missed specks": v["n_fn_speck"], "fragmented": v["n_fragmented"],
            "presence FP": v["presence"]["fp"], "presence FN": v["presence"]["fn"]}


if __name__ == "__main__":
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    rules = a["meta"].get("rules", "brats2025")
    if rules != b["meta"].get("rules", "brats2025"):
        raise SystemExit(f"[paired] A is {rules}, B is {b['meta'].get('rules')}: compare like with like (D-016)")
    rng = np.random.default_rng(0)
    metrics = ("f1_ckpt", "f1", "global_dice", "global_nsd") if rules == "strict" else ("dice", "nsd")
    print(f"rules: {rules}")
    print("metric      region  A_mean  B_mean  diff  CI95            p_perm  B>A  B<A  ties  n  flips")
    for m, r in [(m, r) for m in metrics for r in REGIONS]:
        common = sorted(set(a["cases"]) & set(b["cases"]))
        ids = [i for i in common if a["cases"][i][r][m] is not None and b["cases"][i][r][m] is not None]
        flips = sum((a["cases"][i][r][m] is None) != (b["cases"][i][r][m] is None) for i in common)
        if not ids:
            print(f"{m:11} {r:6} not scored in any common case  flips {flips}")
            continue
        d = np.array([b["cases"][i][r][m] - a["cases"][i][r][m] for i in ids])
        boot = rng.choice(d, (10000, len(d))).mean(1)
        perm = rng.choice([-1, 1], (10000, len(d))) * np.abs(d)
        p = (np.abs(perm.mean(1)) >= abs(d.mean()) - 1e-12).mean()
        am = np.mean([a["cases"][i][r][m] for i in ids]); bm = np.mean([b["cases"][i][r][m] for i in ids])
        print(f"{m:11} {r:6} {am:6.3f}  {bm:6.3f}  {d.mean():+.3f} [{np.percentile(boot,2.5):+.3f},{np.percentile(boot,97.5):+.3f}]"
              f"  {p:.4f}  {(d>0).sum():3}  {(d<0).sum():3}  {(d==0).sum():4}  {len(d)}  {flips}")

    if rules == "strict":
        f4 = lambda v: "–" if v is None else f"{v:.4f}"  # noqa: E731
        print(f"\nMechanism counts A -> B; checkpoint score {f4(a['summary']['checkpoint_score'])} -> "
              f"{f4(b['summary']['checkpoint_score'])}")
        common = sorted(set(a["cases"]) & set(b["cases"]))
        if common:  # case bootstrap of the checkpoint-score difference (same resample for A and B)
            diffs = []
            for idx in rng.integers(0, len(common), (2000, len(common))):
                cs = [_ckpt([a["cases"][common[i]] for i in idx]), _ckpt([b["cases"][common[i]] for i in idx])]
                if None not in cs:
                    diffs.append(cs[1] - cs[0])
            full = _ckpt([b["cases"][i] for i in common]) - _ckpt([a["cases"][i] for i in common])
            print(f"checkpoint score B - A on {len(common)} common cases {full:+.4f}, case-bootstrap 95% CI "
                  f"[{np.percentile(diffs, 2.5):+.4f}, {np.percentile(diffs, 97.5):+.4f}], P(B <= A) "
                  f"{np.mean(np.array(diffs) <= 0):.3f}")
        for r in REGIONS:
            ca, cb = _strict_counts(a, r), _strict_counts(b, r)
            print(f"{r:4} " + "  ".join(f"{k} {ca[k]}->{cb[k]}" for k in ca))
    else:
        print("\nExplain mean Dice change B - A (buckets sum to the change)")
        print("region  change  absent_fp  present_fp  lesion_dice  gt_set   FP groups A->B  TP lesions A->B")
        for r in ("ET", "NET", "CC", "ED", "TC", "WT"):
            e = explain(a, b, r)
            fa, fb = (sum(s["cases"][i][r]["n_fp"] for i in s["cases"]) for s in (a, b))
            ta, tb = (sum(s["cases"][i][r]["n_tp"] for i in s["cases"]) for s in (a, b))
            print(f"{r:6} {sum(e.values()):+.3f}   {e['absent_fp']:+.3f}     {e['present_fp']:+.3f}      "
                  f"{e['lesion_dice']:+.3f}     {e['gt_set']:+.3f}   {fa:3} -> {fb:3}      {ta:3} -> {tb:3}")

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
