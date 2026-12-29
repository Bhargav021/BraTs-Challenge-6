"""BraTS-PEDs scorer: lesion-wise Dice, NSD and HD95 over six regions, under two rule sets.

The only source of reported numbers (CLAUDE.md rule 4, D-001).
- `strict` (default, D-016): the BraTS 2026 PED instance rules (`brats_evaluation` 0.0.8 `config_ped.yaml`,
  Panoptica). Instances are plain 26-connected components of GT and prediction, with no grouping and no size
  cutoff; GT and predicted instances are matched one-to-one by maximum total Dice among overlapping pairs.
  Every stray predicted speck is a false positive. Used for model development and checkpoint selection.
- `brats2025`: the BraTS 2025 PED scorer, BraTS-2024-Metrics `metrics_PED.py` @ 9e8879a in the challenge image
  `lesionwise-evaluation:2025-v1.1.1` (brats-infra 3c04557). GT and predicted lesions are each grouped by a
  5-iteration dilation; predicted groups <= 10 voxels are deleted; GT lesions <= 10 mm^3 are dropped. The
  leaderboard-comparable number.
Both: score = sum(lesion Dice) / (n_GT + n_FP), both-empty = 1, HD95 374 mm per miss or FP, NSD at 1 mm.
Both also list every FP and FN instance (size, GT/predicted label under it, inside the tumour or not) and count
specks (instances <= 10 voxels) separately, so a scorecard shows where the model fails.

    python -m src.metrics.evaluate --pred-dir D --out-dir O [--pred-key pred_post|pred_raw]
    -> scorecard.{json,md} (strict) and scorecard_brats2025.{json,md}

`D` holds `<case>.npz` files written by `src/infer.py` (keys gt, pred_post, pred_raw, spacing,
spacing_default, soft_mean_in_gt, soft_max) plus an optional `meta.json`.
"""
import argparse
import json
import math
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

REGIONS = {"ET": (1,), "NET": (2,), "CC": (3,), "ED": (4,), "TC": (1, 2, 3), "WT": (1, 2, 3, 4)}
CLASSES = ("ET", "NET", "CC", "ED")  # label order 1..4, matches soft_* arrays
HD95_PENALTY = 374.0
GLOBAL_HD95_PENALTY = 373.0  # 2026 parser: inf -> 373 (SRI cube diameter)
SMALL_MM3 = 1000.0
LABELS = ("BG", "ET", "NET", "CC", "ED")
SPECK_VOX = 10  # instances <= 10 voxels are counted apart: the 2025 cutoff, and mostly label noise in GT
STRICT_CONVENTIONS = {
    "instances": "plain 26-connected components of GT and prediction; no grouping, no size cutoff",
    "matching": "one-to-one, maximum total Dice over overlapping pairs (Dice >= 1e-6), linear_sum_assignment",
    "nsd_tol_mm": 1.0, "hd95_penalty": HD95_PENALTY,
    "both_empty": "dice=1, nsd=1, hd95=0", "score": "sum(matched Dice) / (n_gt + n_fp)",
    "f1": "TP / (TP + FP/2 + FN/2), None when both are empty",
    "hd95": "95th percentile of both directions' surface distances pooled (Panoptica)",
    "global": "whole-region Dice/NSD/HD95 as ranked in 2026: NSD at 0.5 voxel, HD95 in voxels (Panoptica passes no "
              "spacing); both-empty None (skipped); one side empty or no overlap 0/0/373",
    "regions": "config_ped.yaml label groups: et [1], netc [2], cc [3], ed [4], tc [1,2,3], wt [1,2,3,4]",
    "speck": f"instance <= {SPECK_VOX} voxels, counted separately (n_fp_speck, n_fn_speck)",
    "source": "BraTS 2026 PED evaluator brats_evaluation 0.0.8 config_ped.yaml (Panoptica)",
}
BRATS2025_CONVENTIONS = {
    "dil_iter": 5, "dil_structure": "generate_binary_structure(3,2)", "connectivity": 26,
    "min_vol_mm3": 10.0, "min_vol_rule": "GT lesions with vol_mm3 <= 10 dropped",
    "pred_rule": "pred components grouped by the same dilation; groups <= 10 voxels deleted before matching",
    "nsd_tol_mm": 1.0, "hd95_penalty": HD95_PENALTY,
    "both_empty": "dice=1, nsd=1, hd95=0", "empty_gt_with_pred": "dice=0, nsd=0, hd95=374",
    "score": "sum(lesion dice) / (n_gt_kept + n_fp)",
    "fp_fn_sizes": "sizes of dilation groups, the 2025 unit; groups <= 10 voxels are deleted, so n_fp_speck is always 0",
    "source": "BraTS-2024-Metrics metrics_PED.py @9e8879a = BraTS 2025 PED image lesionwise-evaluation:2025-v1.1.1",
}
CONVENTIONS = {"strict": STRICT_CONVENTIONS, "brats2025": BRATS2025_CONVENTIONS}
DEFAULT_RULES = "strict"
_CONN26 = np.ones((3, 3, 3), bool)
_DIL = ndimage.generate_binary_structure(3, 2)


def _surface(m):
    return m & ~ndimage.binary_erosion(m, border_value=0)


def _surface_metrics(pred, gt, spacing, tol, pooled=False):
    """(hd95, nsd) between two non-empty bool masks. pooled: HD95 over both directions' distances together
    (Panoptica, 2026); else the larger of the two directed 95th percentiles (2025)."""
    sp, sg = _surface(pred), _surface(gt)
    d_pg = ndimage.distance_transform_edt(~sg, sampling=spacing)[sp]
    d_gp = ndimage.distance_transform_edt(~sp, sampling=spacing)[sg]
    hd95 = np.percentile(np.hstack((d_pg, d_gp)), 95) if pooled else max(np.percentile(d_pg, 95), np.percentile(d_gp, 95))
    nsd = ((d_pg <= tol).mean() + (d_gp <= tol).mean()) / 2  # reference: mean of the two directed fractions
    return float(hd95), float(nsd)


def _union_slices(slices, shape, pad):
    lo = [min(s[i].start for s in slices) for i in range(3)]
    hi = [max(s[i].stop for s in slices) for i in range(3)]
    return tuple(slice(max(0, l - pad), min(n, h + pad)) for l, h, n in zip(lo, hi, shape))


def _majority(labels):
    """Most common label name in an int array of label values."""
    return LABELS[int(np.bincount(labels.astype(np.int64), minlength=len(LABELS)).argmax())]


def _fp_entry(mask, sl, gt, gt_labels):
    """One unmatched predicted instance: size, whether it touches this region's GT, the GT label under most of
    it, and whether most of it lies inside the GT tumour."""
    e = {"vox": int(mask.sum()), "overlaps_gt": bool(gt[sl][mask].any())}
    if gt_labels is not None:
        under = gt_labels[sl][mask]
        e["under"] = _majority(under)
        e["in_tumour"] = bool(2 * (under > 0).sum() > under.size)
    return e


def _fn_entry(mask, sl, vox_mm3, pred_labels):
    """One missed GT instance: size and the predicted label covering most of it."""
    e = {"vox": int(mask.sum()), "vol_mm3": float(mask.sum()) * vox_mm3}
    if pred_labels is not None:
        e["pred_under"] = _majority(pred_labels[sl][mask])
    return e


def _global(gt, pred):
    """Whole-region Dice/NSD/HD95 exactly as the 2026 PED evaluator computes them (parity-checked, D-016).
    Panoptica calls its global metrics without voxel spacing, so NSD uses a 0.5-voxel tolerance (only surface voxels
    that coincide count) and HD95 is in voxels. Both empty: None (NaN there, skipped by the mean). One side empty or
    no overlap: 0 / 0 / 373."""
    if not gt.any() and not pred.any():
        return {"global_dice": None, "global_nsd": None, "global_hd95": None}
    if not (gt & pred).any():
        return {"global_dice": 0.0, "global_nsd": 0.0, "global_hd95": GLOBAL_HD95_PENALTY}
    box = _union_slices(ndimage.find_objects((gt | pred).astype(np.uint8)), gt.shape, 1)
    hd95, nsd = _surface_metrics(pred[box], gt[box], (1., 1., 1.), 0.5, pooled=True)
    return {"global_dice": float(2.0 * (gt & pred).sum() / (gt.sum() + pred.sum())), "global_nsd": nsd, "global_hd95": hd95}


def _aggregate(lesions, fp, gt, pred, extra):
    """Shared tail of both rule sets: case score from per-lesion results and the FP list."""
    n_gt, n_fp = len(lesions), len(fp)
    n_tp = sum(l["detected"] for l in lesions)
    if n_gt + n_fp == 0:  # both empty (or, under 2025 rules, only dropped GT and no FP)
        dice, nsd, hd95 = 1.0, 1.0, 0.0
    else:
        den = n_gt + n_fp
        dice = sum(l["dice"] for l in lesions) / den
        nsd = sum(l["nsd"] for l in lesions) / den
        hd95 = (sum(l["hd95"] for l in lesions) + HD95_PENALTY * n_fp) / den
    fn = [l["fn"] for l in lesions if not l["detected"]]
    return {"dice": float(dice), "nsd": float(nsd), "hd95": float(hd95), "n_gt": n_gt, "n_tp": n_tp,
            "n_fn": n_gt - n_tp, "n_fp": n_fp,
            "n_fp_speck": sum(e["vox"] <= SPECK_VOX for e in fp), "n_fn_speck": sum(e["vox"] <= SPECK_VOX for e in fn),
            "f1": n_tp / (n_tp + 0.5 * n_fp + 0.5 * (n_gt - n_tp)) if n_gt + n_fp else None,
            "gt_any": bool(gt.any()), "pred_any": bool(pred.any()),
            "lesions": [{k: v for k, v in l.items() if k != "fn"} for l in lesions], "fp": fp, "fn": fn, **extra}


def instance_scores(gt: np.ndarray, pred: np.ndarray, spacing: tuple = (1., 1., 1.), nsd_tol_mm: float = 1.0,
                    gt_labels: "np.ndarray | None" = None, pred_labels: "np.ndarray | None" = None) -> dict:
    """Strict (BraTS 2026 PED) scores for one region of one case; gt/pred are bool masks (D, H, W).
    gt_labels/pred_labels (full label maps) only enrich the FP/FN lists."""
    gt, pred = np.asarray(gt, bool), np.asarray(pred, bool)
    spacing = tuple(float(s) for s in spacing)
    vox_mm3 = float(np.prod(spacing))
    gl, ng = ndimage.label(gt, _CONN26)
    pl, npr = ndimage.label(pred, _CONN26)
    gs, ps = np.bincount(gl.ravel(), minlength=ng + 1), np.bincount(pl.ravel(), minlength=npr + 1)
    both = (gl > 0) & (pl > 0)
    pairs, inter = np.unique(gl[both].astype(np.int64) * (npr + 1) + pl[both], return_counts=True)
    gi, pi = pairs // (npr + 1), pairs % (npr + 1)
    n_overlap = np.bincount(gi, minlength=ng + 1)  # predicted pieces touching each GT instance
    match = {}
    if len(pairs):  # Panoptica MaxBipartiteMatching: cost 1 - Dice, non-overlapping pairs cost 1 + eps
        cost = np.full((ng, npr), 1.0 + 1e-6)
        cost[gi - 1, pi - 1] = 1.0 - 2.0 * inter / (gs[gi] + ps[pi])
        rows, cols = linear_sum_assignment(cost)
        match = {int(r) + 1: int(c) + 1 for r, c in zip(rows, cols) if cost[r, c] < 1.0}
    gsl, psl = ndimage.find_objects(gl), ndimage.find_objects(pl)
    lesions = []
    for g in range(1, ng + 1):
        p = match.get(g)
        base = {"vol_mm3": float(gs[g]) * vox_mm3, "n_overlap": int(n_overlap[g])}
        if p is None:
            lesions.append({**base, "dice": 0.0, "nsd": 0.0, "hd95": HD95_PENALTY, "detected": False,
                            "fn": _fn_entry(gl[gsl[g - 1]] == g, gsl[g - 1], vox_mm3, pred_labels)})
            continue
        box = _union_slices([gsl[g - 1], psl[p - 1]], gt.shape, 1)
        gg, pp = gl[box] == g, pl[box] == p
        hd95, nsd = _surface_metrics(pp, gg, spacing, nsd_tol_mm, pooled=True)
        lesions.append({**base, "dice": float(2.0 * (gg & pp).sum() / (gs[g] + ps[p])), "nsd": nsd, "hd95": hd95,
                        "detected": True})
    matched = set(match.values())
    fp = [_fp_entry(pl[psl[k - 1]] == k, psl[k - 1], gt, gt_labels) for k in range(1, npr + 1) if k not in matched]
    return _aggregate(lesions, fp, gt, pred, {"n_gt_tiny": 0, **_global(gt, pred)})


def lesion_scores(gt: np.ndarray, pred: np.ndarray, spacing: tuple = (1., 1., 1.), dil_iter: int = 5,
                  min_vol_mm3: float = 10.0, nsd_tol_mm: float = 1.0, min_pred_vox: int = 10,
                  gt_labels: "np.ndarray | None" = None, pred_labels: "np.ndarray | None" = None) -> dict:
    """BraTS 2025 lesion-wise scores for one region of one case; gt/pred are bool masks (D, H, W)."""
    gt, pred = np.asarray(gt, bool), np.asarray(pred, bool)
    spacing = tuple(float(s) for s in spacing)
    vox_mm3 = float(np.prod(spacing))
    dil_lab, _ = ndimage.label(ndimage.binary_dilation(gt, _DIL, iterations=dil_iter) if dil_iter else gt, _CONN26)
    gt_comb = np.where(gt, dil_lab, 0)  # GT components grouped by dilated component
    pred_dil, _ = ndimage.label(ndimage.binary_dilation(pred, _DIL, iterations=dil_iter) if dil_iter else pred, _CONN26)
    pred_lab = np.where(pred, pred_dil, 0)  # predicted components grouped like GT
    pred_sizes = np.bincount(pred_lab.ravel())
    small = pred_sizes <= min_pred_vox  # reference deletes predicted groups <= 10 voxels before matching
    small[0] = False
    pred_lab[small[pred_lab]] = 0
    n_pred = int((pred_sizes[1:] > min_pred_vox).sum())
    pred_slices = ndimage.find_objects(pred_lab)
    matched_all, lesions, n_tiny = set(), [], 0
    for k, sl in enumerate(ndimage.find_objects(gt_comb), start=1):
        if sl is None:
            continue
        crop = _union_slices([sl], gt.shape, dil_iter + 1)
        les = gt_comb[crop] == k
        roi = ndimage.binary_dilation(les, _DIL, iterations=dil_iter) if dil_iter else les
        ids = [int(i) for i in np.unique(pred_lab[crop][roi]) if i]
        matched_all.update(ids)
        vol = float(les.sum()) * vox_mm3
        if vol <= min_vol_mm3:
            n_tiny += 1
            continue
        if not ids:
            lesions.append({"vol_mm3": vol, "n_overlap": 0, "dice": 0.0, "nsd": 0.0, "hd95": HD95_PENALTY,
                            "detected": False, "fn": _fn_entry(gt_comb[sl] == k, sl, vox_mm3, pred_labels)})
            continue
        # crop covering the lesion and every matched pred component (they may extend past the ROI)
        # ponytail: box spans whole matched pred components; one huge pred blob over N lesions costs
        # O(N x volume) per region. Clip per lesion if a real run is slow.
        box = _union_slices([sl] + [pred_slices[i - 1] for i in ids], gt.shape, 1)
        g = gt_comb[box] == k
        p = np.isin(pred_lab[box], ids)
        dice = 2.0 * (g & p).sum() / (g.sum() + pred_sizes[ids].sum())
        hd95, nsd = _surface_metrics(p, g, spacing, nsd_tol_mm)
        lesions.append({"vol_mm3": vol, "n_overlap": len(ids), "dice": float(dice), "nsd": nsd, "hd95": hd95,
                        "detected": True})
    fp = [_fp_entry(pred_lab[pred_slices[k - 1]] == k, pred_slices[k - 1], gt, gt_labels)
          for k in range(1, len(pred_slices) + 1) if pred_slices[k - 1] is not None and k not in matched_all]
    assert len(fp) == n_pred - len(matched_all)
    return _aggregate(lesions, fp, gt, pred, {"n_gt_tiny": n_tiny, **_global(gt, pred)})


RULE_FNS = {"strict": instance_scores, "brats2025": lesion_scores}


def score_case(gt_labels: np.ndarray, pred_labels: np.ndarray, spacing: tuple = (1., 1., 1.),
               rules: str = DEFAULT_RULES) -> dict:
    fn = RULE_FNS[rules]
    return {r: fn(np.isin(gt_labels, labs), np.isin(pred_labels, labs), spacing,
                  gt_labels=gt_labels, pred_labels=pred_labels) for r, labs in REGIONS.items()}


def _clean(v):
    return None if isinstance(v, float) and not math.isfinite(v) else v


def _score_file(f: Path, pred_key: str, rules: str) -> dict:
    z = np.load(f)
    c = score_case(z["gt"], z[pred_key], tuple(z["spacing"]), rules)
    c["soft"] = {name: {cls: _clean(float(v)) for cls, v in zip(CLASSES, z[key])}
                 for name, key in (("mean_in_gt", "soft_mean_in_gt"), ("max", "soft_max"))}
    c["spacing_default"] = bool(z["spacing_default"])
    return c


def score_run(pred_dir: "str | Path", pred_key: str = "pred_post", rules: str = DEFAULT_RULES) -> dict:
    pred_dir = Path(pred_dir)
    meta_path = pred_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta = {k: _clean(v) for k, v in meta.items()}  # non-finite (e.g. diverged ckpt score) -> null
    meta["n_failed"] = len(meta.get("failed", []))
    meta["pred_key"] = pred_key
    meta["rules"] = rules
    files = sorted(p for p in pred_dir.glob("*.npz") if not p.name.startswith("."))  # skip infer tmp files
    with Pool(min(len(files), os.cpu_count() or 1) or 1) as pool:  # cases are independent
        cases = dict(zip((f.stem for f in files), pool.map(partial(_score_file, pred_key=pred_key, rules=rules), files)))
    if not cases:
        raise SystemExit(f"[evaluate] no *.npz in {pred_dir}: nothing to score")
    meta["n_scored"] = len(cases)
    meta["n_spacing_default"] = sum(c["spacing_default"] for c in cases.values())
    # a killed or stale infer run leaves fewer npz than the split has cases
    meta["incomplete"] = meta.get("n_total") is not None and len(cases) + meta["n_failed"] != meta["n_total"]
    regions = {}
    for r in REGIONS:
        per = {cid: c[r] for cid, c in cases.items()}
        d = [v["dice"] for v in per.values()]
        n = [v["nsd"] for v in per.values()]
        small = [l["detected"] for v in per.values() for l in v["lesions"] if l["vol_mm3"] < SMALL_MM3]
        fps = [e for v in per.values() for e in v["fp"]]
        fns = [e for v in per.values() for e in v["fn"]]
        found = [l for v in per.values() for l in v["lesions"] if l["detected"]]
        regions[r] = {
            "dice_mean": _mean(d), "dice_median": _median(d),
            # official mean counts both-empty cases as 1; this one only averages cases where GT has the region
            "dice_mean_present": _mean([v["dice"] for v in per.values() if v["gt_any"]]),
            "nsd_mean": _mean(n), "nsd_median": _median(n),
            "hd95_mean": _mean([v["hd95"] for v in per.values()]),
            "n_cases": len(per),
            "n_gt_present": sum(v["gt_any"] for v in per.values()),
            "n_both_empty": sum(not v["gt_any"] and not v["pred_any"] for v in per.values()),
            "n_empty_gt_fp": sum(not v["gt_any"] and v["pred_any"] for v in per.values()),
            **{k: sum(v[k] for v in per.values()) for k in ("n_tp", "n_fn", "n_fp", "n_gt_tiny", "n_fp_speck", "n_fn_speck")},
            "f1_mean": _mean([v["f1"] for v in per.values() if v["f1"] is not None]),
            # 2026 view: whole-region metrics, both-empty cases skipped
            **{f"{k}_mean": _mean([v[k] for v in per.values() if v[k] is not None])
               for k in ("global_dice", "global_nsd", "global_hd95")},
            # case-level presence: did the model emit the class at all, against whether GT has it
            "presence": {"tp": sum(v["gt_any"] and v["pred_any"] for v in per.values()),
                         "fp": sum(not v["gt_any"] and v["pred_any"] for v in per.values()),
                         "fn": sum(v["gt_any"] and not v["pred_any"] for v in per.values()),
                         "tn": sum(not v["gt_any"] and not v["pred_any"] for v in per.values())},
            # where it fails: FP instances by size and by the GT label under them; FN by size and by what was predicted
            "fp_size": _bands(e["vox"] for e in fps),
            "fp_under": _count(e.get("under") for e in fps),
            "fp_in_tumour": sum(bool(e.get("in_tumour")) for e in fps),
            "fp_touching_gt": sum(e["overlaps_gt"] for e in fps),
            "fn_size": _bands(e["vox"] for e in fns),
            "fn_pred_under": _count(e.get("pred_under") for e in fns),
            "n_fragmented": sum(l["n_overlap"] > 1 for l in found),
            "n_extra_pieces": sum(l["n_overlap"] - 1 for l in found),
            "n_gt_lesions": sum(v["n_gt"] for v in per.values()),
            "small_detect_rate": (sum(small) / len(small)) if small else None,
            "worst5": [cid for cid, _ in sorted(per.items(), key=lambda kv: (kv[1]["dice"], kv[0]))[:5]],
        }
    return {"meta": meta, "conventions": CONVENTIONS[rules], "regions": regions, "cases": cases}


def _bands(sizes):
    b = {"speck_le10": 0, "small_11_50": 0, "island_gt50": 0}
    for n in sizes:
        b["speck_le10" if n <= SPECK_VOX else "small_11_50" if n <= 50 else "island_gt50"] += 1
    return b


def _count(names):
    out = {}
    for n in names:
        if n is not None:
            out[n] = out.get(n, 0) + 1
    return out


def _mean(x):
    return float(np.mean(x)) if x else None


def _median(x):
    return float(np.median(x)) if x else None


def _fmt(v):
    return "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def _fmt_counts(d):
    return ", ".join(f"{k} {n}" for k, n in sorted(d.items(), key=lambda kv: -kv[1])) or "–"


def render_md(sc: dict) -> str:
    m = sc["meta"]
    lines = [f"# Scorecard ({m.get('rules', '?')} rules)", "",
             f"ckpt: `{m.get('ckpt', '?')}` (epoch {m.get('ckpt_epoch', '?')}) · pred: `{m['pred_key']}` · "
             f"gate: {m.get('gate', '?')} · tta: {m.get('tta', '?')} · scored {m['n_scored']} · failed {m['n_failed']}",
             *([f"**INCOMPLETE:** scored {m['n_scored']} + failed {m['n_failed']} != {m['n_total']} cases in split"]
               if m.get("incomplete") else []),
             *([f"spacing: {m['n_spacing_default']}/{m['n_scored']} cases had no spacing in the .pt; assumed 1 mm isotropic"]
               if m.get("n_spacing_default") else []),
             "", "| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty"
             " | empty-GT FP | TP | FN | FP | tiny GT | small det | F1 | global Dice | presence TP/FP/FN/TN |",
             "|" + "---|" * 18]
    for r, v in sc["regions"].items():
        cols = ("dice_mean", "dice_mean_present", "dice_median", "nsd_mean", "nsd_median", "hd95_mean", "n_gt_present", "n_both_empty",
                "n_empty_gt_fp", "n_tp", "n_fn", "n_fp", "n_gt_tiny", "small_detect_rate", "f1_mean", "global_dice_mean")
        pr = v["presence"]
        lines.append(f"| {r} | " + " | ".join(_fmt(v[c]) for c in cols) + f" | {pr['tp']}/{pr['fp']}/{pr['fn']}/{pr['tn']} |")
    lines += ["", "## Where it fails", "",
              "FP = predicted instances with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.",
              "\"under\" = GT label under most of the FP; FN \"predicted as\" = predicted label over most of the miss.", ""]
    for r, v in sc["regions"].items():
        fs, ns = v["fp_size"], v["fn_size"]
        lines.append(f"- **{r}**: FP {v['n_fp']} (specks {fs['speck_le10']}, small {fs['small_11_50']}, "
                     f"islands {fs['island_gt50']}; in tumour {v['fp_in_tumour']}, touching own GT {v['fp_touching_gt']}; "
                     f"under {_fmt_counts(v['fp_under'])}) · FN {v['n_fn']} (specks {ns['speck_le10']}, small "
                     f"{ns['small_11_50']}, lesions {ns['island_gt50']}; predicted as {_fmt_counts(v['fn_pred_under'])}) · "
                     f"fragmented lesions {v['n_fragmented']} (+{v['n_extra_pieces']} pieces)")
    lines += ["", "## Worst 5 cases per region (by lesion-wise Dice)", ""]
    lines += [f"- {r}: {', '.join(v['worst5'])}" for r, v in sc["regions"].items()]
    if m.get("failed"):
        lines += ["", "## Failed cases", ""] + [f"- {f['id']}: {f.get('error', '')}" for f in m["failed"]]
    lines += ["", "## Conventions", ""] + [f"- {k}: {v}" for k, v in sc["conventions"].items()]
    return "\n".join(lines) + "\n"


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pred-key", default="pred_post", choices=("pred_post", "pred_raw"))
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for rules, stem in (("strict", "scorecard"), ("brats2025", "scorecard_brats2025")):
        sc = score_run(a.pred_dir, a.pred_key, rules)
        (out / f"{stem}.json").write_text(json.dumps(sc, indent=1, allow_nan=False))
        (out / f"{stem}.md").write_text(render_md(sc))
        print(f"[evaluate] {rules}: scored {sc['meta']['n_scored']} cases (failed {sc['meta']['n_failed']}) -> "
              f"{out / stem}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
