"""Official-style BraTS-PEDs scorer: lesion-wise Dice, NSD and HD95 over six regions.

The only source of reported numbers (CLAUDE.md rule 4, D-001). Conventions follow the
BraTS-2023-Metrics reference (`metrics.py`, PED entry): GT lesions grouped by a 3-iteration
dilation, 26-connectivity, GT lesions <= 50 mm^3 dropped, unmatched predicted components
count as FP lesions, both-empty scores 1. BraTS 2025 values are unconfirmed (see
docs/OPEN-QUESTIONS.md).

    python -m src.metrics.evaluate --pred-dir D --out-dir O [--pred-key pred_post|pred_raw]

`D` holds `<case>.npz` files written by `src/infer.py` (keys gt, pred_post, pred_raw, spacing,
spacing_default, soft_mean_in_gt, soft_max) plus an optional `meta.json`.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

REGIONS = {"ET": (1,), "NET": (2,), "CC": (3,), "ED": (4,), "TC": (1, 2, 3), "WT": (1, 2, 3, 4)}
CLASSES = ("ET", "NET", "CC", "ED")  # label order 1..4, matches soft_* arrays
HD95_PENALTY = 374.0
SMALL_MM3 = 1000.0
CONVENTIONS = {
    "dil_iter": 3, "dil_structure": "generate_binary_structure(3,2)", "connectivity": 26,
    "min_vol_mm3": 50.0, "min_vol_rule": "GT lesions with vol_mm3 <= 50 dropped",
    "nsd_tol_mm": 1.0, "hd95_penalty": HD95_PENALTY,
    "both_empty": "dice=1, nsd=1, hd95=0", "empty_gt_with_pred": "dice=0, nsd=0, hd95=374",
    "score": "sum(lesion dice) / (n_gt_kept + n_fp)",
    "source": "BraTS-2023-Metrics metrics.py PED; 2025 unconfirmed",
}
_CONN26 = np.ones((3, 3, 3), bool)
_DIL = ndimage.generate_binary_structure(3, 2)


def _surface(m):
    return m & ~ndimage.binary_erosion(m, border_value=0)


def _surface_metrics(pred, gt, spacing, tol):
    """(hd95, nsd) between two non-empty bool masks."""
    sp, sg = _surface(pred), _surface(gt)
    d_pg = ndimage.distance_transform_edt(~sg, sampling=spacing)[sp]
    d_gp = ndimage.distance_transform_edt(~sp, sampling=spacing)[sg]
    hd95 = max(np.percentile(d_pg, 95), np.percentile(d_gp, 95))
    nsd = ((d_pg <= tol).sum() + (d_gp <= tol).sum()) / (d_pg.size + d_gp.size)
    return float(hd95), float(nsd)


def _union_slices(slices, shape, pad):
    lo = [min(s[i].start for s in slices) for i in range(3)]
    hi = [max(s[i].stop for s in slices) for i in range(3)]
    return tuple(slice(max(0, l - pad), min(n, h + pad)) for l, h, n in zip(lo, hi, shape))


def lesion_scores(gt: np.ndarray, pred: np.ndarray, spacing: tuple = (1., 1., 1.), dil_iter: int = 3,
                  min_vol_mm3: float = 50.0, nsd_tol_mm: float = 1.0) -> dict:
    """Lesion-wise scores for one region of one case; gt/pred are bool masks (D, H, W)."""
    gt, pred = np.asarray(gt, bool), np.asarray(pred, bool)
    spacing = tuple(float(s) for s in spacing)
    vox_mm3 = float(np.prod(spacing))
    dil_lab, _ = ndimage.label(ndimage.binary_dilation(gt, _DIL, iterations=dil_iter) if dil_iter else gt, _CONN26)
    gt_comb = np.where(gt, dil_lab, 0)  # GT components grouped by dilated component
    pred_lab, n_pred = ndimage.label(pred, _CONN26)
    pred_sizes = np.bincount(pred_lab.ravel(), minlength=n_pred + 1)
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
            lesions.append({"vol_mm3": vol, "dice": 0.0, "nsd": 0.0, "hd95": HD95_PENALTY, "detected": False})
            continue
        # crop covering the lesion and every matched pred component (they may extend past the ROI)
        # ponytail: box spans whole matched pred components; one huge pred blob over N lesions costs
        # O(N x volume) per region. Clip per lesion if a real run is slow.
        box = _union_slices([sl] + [pred_slices[i - 1] for i in ids], gt.shape, 1)
        g = gt_comb[box] == k
        p = np.isin(pred_lab[box], ids)
        dice = 2.0 * (g & p).sum() / (g.sum() + pred_sizes[ids].sum())
        hd95, nsd = _surface_metrics(p, g, spacing, nsd_tol_mm)
        lesions.append({"vol_mm3": vol, "dice": float(dice), "nsd": nsd, "hd95": hd95, "detected": True})
    n_gt, n_fp = len(lesions), n_pred - len(matched_all)
    n_tp = sum(l["detected"] for l in lesions)
    if n_gt + n_fp == 0:  # both empty, or only sub-threshold GT and no FP
        dice, nsd, hd95 = 1.0, 1.0, 0.0
    else:
        den = n_gt + n_fp
        dice = sum(l["dice"] for l in lesions) / den
        nsd = sum(l["nsd"] for l in lesions) / den
        hd95 = (sum(l["hd95"] for l in lesions) + HD95_PENALTY * n_fp) / den
    return {"dice": float(dice), "nsd": float(nsd), "hd95": float(hd95), "n_gt": n_gt, "n_tp": n_tp,
            "n_fn": n_gt - n_tp, "n_fp": n_fp, "n_gt_tiny": n_tiny,
            "gt_any": bool(gt.any()), "pred_any": bool(pred.any()), "lesions": lesions}


def score_case(gt_labels: np.ndarray, pred_labels: np.ndarray, spacing: tuple = (1., 1., 1.)) -> dict:
    return {r: lesion_scores(np.isin(gt_labels, labs), np.isin(pred_labels, labs), spacing)
            for r, labs in REGIONS.items()}


def _clean(v):
    return None if isinstance(v, float) and not math.isfinite(v) else v


def score_run(pred_dir: "str | Path", pred_key: str = "pred_post") -> dict:
    pred_dir = Path(pred_dir)
    meta_path = pred_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta = {k: _clean(v) for k, v in meta.items()}  # non-finite (e.g. diverged ckpt score) -> null
    meta["n_failed"] = len(meta.get("failed", []))
    meta["pred_key"] = pred_key
    cases = {}
    for f in sorted(p for p in pred_dir.glob("*.npz") if not p.name.startswith(".")):  # skip infer tmp files
        z = np.load(f)
        c = score_case(z["gt"], z[pred_key], tuple(z["spacing"]))
        c["soft"] = {name: {cls: _clean(float(v)) for cls, v in zip(CLASSES, z[key])}
                     for name, key in (("mean_in_gt", "soft_mean_in_gt"), ("max", "soft_max"))}
        c["spacing_default"] = bool(z["spacing_default"])
        cases[f.stem] = c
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
            **{k: sum(v[k] for v in per.values()) for k in ("n_tp", "n_fn", "n_fp", "n_gt_tiny")},
            "n_gt_lesions": sum(v["n_gt"] for v in per.values()),
            "small_detect_rate": (sum(small) / len(small)) if small else None,
            "worst5": [cid for cid, _ in sorted(per.items(), key=lambda kv: (kv[1]["dice"], kv[0]))[:5]],
        }
    return {"meta": meta, "conventions": CONVENTIONS, "regions": regions, "cases": cases}


def _mean(x):
    return float(np.mean(x)) if x else None


def _median(x):
    return float(np.median(x)) if x else None


def _fmt(v):
    return "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def render_md(sc: dict) -> str:
    m = sc["meta"]
    lines = ["# Scorecard", "",
             f"ckpt: `{m.get('ckpt', '?')}` (epoch {m.get('ckpt_epoch', '?')}) · pred: `{m['pred_key']}` · "
             f"gate: {m.get('gate', '?')} · tta: {m.get('tta', '?')} · scored {m['n_scored']} · failed {m['n_failed']}",
             *([f"**INCOMPLETE:** scored {m['n_scored']} + failed {m['n_failed']} != {m['n_total']} cases in split"]
               if m.get("incomplete") else []),
             *([f"spacing: {m['n_spacing_default']}/{m['n_scored']} cases had no spacing in the .pt; assumed 1 mm isotropic"]
               if m.get("n_spacing_default") else []),
             "", "| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty"
             " | empty-GT FP | TP | FN | FP | tiny GT | small det |",
             "|" + "---|" * 15]
    for r, v in sc["regions"].items():
        cols = ("dice_mean", "dice_mean_present", "dice_median", "nsd_mean", "nsd_median", "hd95_mean", "n_gt_present", "n_both_empty",
                "n_empty_gt_fp", "n_tp", "n_fn", "n_fp", "n_gt_tiny", "small_detect_rate")
        lines.append(f"| {r} | " + " | ".join(_fmt(v[c]) for c in cols) + " |")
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
    sc = score_run(a.pred_dir, a.pred_key)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scorecard.json").write_text(json.dumps(sc, indent=1, allow_nan=False))
    (out / "scorecard.md").write_text(render_md(sc))
    print(f"[evaluate] scored {sc['meta']['n_scored']} cases (failed {sc['meta']['n_failed']}) -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
