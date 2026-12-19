"""Write per-case predictions for the official scorer (src/metrics/evaluate.py).

    python -m src.infer --ckpt P --splits S --data-dir D --out-dir O [--device cpu|cuda] [--no-gate] [--limit N]
    python -m src.infer --labels-only --split train|val|all --splits S --data-dir D --out-dir O

Reuses the training script's model, normalization and sliding-window inference
(codebase/Bratsv18.py) so evaluation sees exactly what training validated. No TTA.
Per case: O/<id>.npz {pred_raw, pred_post, gt (uint8, (D,H,W)), spacing, spacing_default,
soft_mean_in_gt[4], soft_max[4]}; plus O/meta.json. Failed cases are recorded, never dropped.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "codebase" / "Bratsv18.py"
sys.path.insert(0, str(SCRIPT.parent))
import Bratsv18 as B  # noqa: E402

_CONN26 = np.ones((3, 3, 3), bool)
TRAIN_HW = (240, 155)  # (H, W) of the training cache layout (C, D, H, W)


def _ids(splits: Path, split: str) -> list:
    s = json.loads(Path(splits).read_text())
    return {"train": s["train_ids"], "val": s["val_ids"], "all": s["train_ids"] + s["val_ids"]}[split]


def _git_sha() -> "str | None":
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def _label_audit(lab: np.ndarray) -> dict:
    out = {"voxels": [int((lab == c).sum()) for c in range(1, 5)], "comp_sizes": {}}
    for c in range(1, 5):
        cl, n = ndimage.label(lab == c, _CONN26)
        out["comp_sizes"][str(c)] = sorted(np.bincount(cl.ravel())[1:].tolist(), reverse=True) if n else []
    return out


def _predict_case(model, raw: dict, device) -> dict:
    # Training cache (InputScans_Final) is (D, 240, 155) with D cropped per case. Kaggle
    # brats-dataset is (155, 240, 240): permuted + flipped, scored 2026-12-17 as garbage.
    # ponytail: shape-only guard; store an orientation code in the .pt when the cache is rebuilt.
    if tuple(raw["label"].shape[1:]) != TRAIN_HW or raw["image"].shape[1:] != raw["label"].shape:
        raise ValueError(f"image {tuple(raw['image'].shape)} / label {tuple(raw['label'].shape)} "
                         f"is not the training layout (C, D, {TRAIN_HW[0]}, {TRAIN_HW[1]}) / (D, {TRAIN_HW[0]}, {TRAIN_HW[1]})")
    spacing = B._extract_spacing(raw)  # returns the DEFAULT_VOXEL_SPACING object itself on fallback
    img = B.nnunet_normalization(raw.pop("image").float())  # (C, D, H, W)
    gt = raw.pop("label").numpy().astype(np.uint8)          # (D, H, W); labels are 0..4
    pm = B.sliding_window_inference(model, img, patch_size=B.PATCH_SIZE, overlap=B.HD95_SLIDING_OVERLAP,
                                    device=device, use_tta=False)  # (5, D, H, W) probs
    del img
    post, _ = B.postprocess(pm.unsqueeze(0), already_probs=True)
    p = pm.numpy()
    soft_mean = [float(p[c][gt == c].mean()) if (gt == c).any() else np.nan for c in range(1, 5)]
    return {
        "pred_raw": p.argmax(0).astype(np.uint8), "pred_post": post[0].numpy().astype(np.uint8),
        "gt": gt, "spacing": np.asarray(spacing, np.float32),
        "spacing_default": np.bool_(spacing is B.DEFAULT_VOXEL_SPACING),
        "soft_mean_in_gt": np.asarray(soft_mean, np.float32),
        "soft_max": np.asarray([p[c].max() for c in range(1, 5)], np.float32),
    }


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--no-gate", action="store_true", help="argmax ungated CLS softmax (WT_CONDITIONAL_GATING=False)")
    ap.add_argument("--limit", type=int, help="first N cases only (timing probe)")
    ap.add_argument("--labels-only", action="store_true", help="write label_audit.json, no model")
    ap.add_argument("--split", default="val", choices=("train", "val", "all"))
    a = ap.parse_args(argv)
    if not a.labels_only and not a.ckpt:
        ap.error("--ckpt is required unless --labels-only")
    out, data = Path(a.out_dir), Path(a.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = _ids(a.splits, a.split)[: a.limit]

    if a.labels_only:
        audit = {}
        for i, f in enumerate(ids, 1):
            try:
                audit[Path(f).stem] = _label_audit(torch.load(data / f, map_location="cpu", weights_only=False)["label"].numpy())
                print(f"[labels] {i}/{len(ids)} {f}", flush=True)
            except Exception as e:  # recorded in label_audit.json, never dropped
                audit[Path(f).stem] = {"error": f"{type(e).__name__}: {e}"}
                print(f"[labels] {i}/{len(ids)} {f} FAILED {type(e).__name__}: {e}", flush=True)
        (out / "label_audit.json").write_text(json.dumps(audit))
        return 0

    device = torch.device(a.device)
    # own checkpoints only (weights_only=False runs pickle). CPU first: resume ckpts can be ~17 GB.
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = B.UNet3D(f=B.INIT_FILTERS, use_sigmoid=B.USE_SIGMOID_HEADS, use_et_branch=B.USE_ET_BRANCH)
    sd = ck.get("model") or ck.get("model_state_dict") or ck  # best ckpt / resume ckpt / bare state_dict
    model.load_state_dict(sd, strict=True)  # architecture drift aborts the run
    model.to(device).eval()
    ck_epoch, ck_score = ck.get("epoch"), ck.get("combined_score")
    del ck
    meta = {"ckpt": str(a.ckpt), "ckpt_epoch": ck_epoch, "ckpt_combined_score": ck_score,
            "git_sha": _git_sha(), "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
            "gate": "none" if a.no_gate else "wt", "tta": False, "device": a.device, "split": a.split,
            "n_total": len(ids), "n_ok": 0, "failed": [], "sec_per_case": None}
    gate_before = B.WT_CONDITIONAL_GATING
    B.WT_CONDITIONAL_GATING = not a.no_gate
    secs = []
    try:
        for i, f in enumerate(ids, 1):
            t0 = time.perf_counter()
            dst, tmp = out / f"{Path(f).stem}.npz", out / f".{Path(f).stem}.tmp.npz"
            try:
                raw = torch.load(data / f, map_location="cpu", weights_only=False)
                with torch.no_grad():
                    np.savez_compressed(tmp, **_predict_case(model, raw, device))
                os.replace(tmp, dst)  # never leave a truncated npz for the scorer to glob
                meta["n_ok"] += 1
                secs.append(time.perf_counter() - t0)
                print(f"[infer] {i}/{len(ids)} {Path(f).stem} {secs[-1]:.1f}s", flush=True)
            except Exception as e:  # recorded in meta.json, surfaced as n_failed by the scorer
                meta["failed"].append({"id": Path(f).stem, "error": f"{type(e).__name__}: {e}"})
                print(f"[infer] {i}/{len(ids)} {Path(f).stem} FAILED {type(e).__name__}: {e}", flush=True)
                tmp.unlink(missing_ok=True)
                dst.unlink(missing_ok=True)  # stale npz from an earlier run must not be scored
            meta["sec_per_case"] = float(np.mean(secs)) if secs else None
            (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))  # survives a kill mid-run
    finally:
        B.WT_CONDITIONAL_GATING = gate_before
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"[infer] ok={meta['n_ok']} failed={len(meta['failed'])} sec/case={meta['sec_per_case']}", flush=True)
    return 0 if meta["n_ok"] or not ids else 1  # every case failing = systemic problem


if __name__ == "__main__":
    raise SystemExit(main())
