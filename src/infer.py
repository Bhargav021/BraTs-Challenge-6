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
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "codebase" / "Bratsv18.py"
sys.path.insert(0, str(SCRIPT.parent))
import Bratsv18 as B  # noqa: E402

_CONN26 = np.ones((3, 3, 3), bool)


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
    spacing_raw = raw.get("spacing", raw.get("voxel_spacing"))
    spacing = B._extract_spacing(raw)
    img = B.nnunet_normalization(raw["image"].float())  # (C, D, H, W)
    gt = raw["label"].long().numpy()                     # (D, H, W)
    pm = B.sliding_window_inference(model, img, patch_size=B.PATCH_SIZE, overlap=0.5,
                                    device=device, use_tta=False)  # (5, D, H, W) probs
    post, _ = B.postprocess(pm.unsqueeze(0), already_probs=True)
    p = pm.numpy()
    soft_mean = [float(p[c][gt == c].mean()) if (gt == c).any() else np.nan for c in range(1, 5)]
    return {
        "pred_raw": p.argmax(0).astype(np.uint8), "pred_post": post[0].numpy().astype(np.uint8),
        "gt": gt.astype(np.uint8), "spacing": np.asarray(spacing, np.float32),
        "spacing_default": np.bool_(spacing_raw is None),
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
            audit[Path(f).stem] = _label_audit(torch.load(data / f, map_location="cpu", weights_only=False)["label"].numpy())
            print(f"[labels] {i}/{len(ids)} {f}", flush=True)
        (out / "label_audit.json").write_text(json.dumps(audit))
        return 0

    device = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    model = B.UNet3D(f=B.INIT_FILTERS, use_sigmoid=B.USE_SIGMOID_HEADS, use_et_branch=B.USE_ET_BRANCH)
    model.load_state_dict(ck.get("model", ck) if isinstance(ck, dict) else ck, strict=True)  # drift aborts
    model.to(device).eval()
    meta = {"ckpt": str(a.ckpt), "ckpt_epoch": ck.get("epoch"), "ckpt_combined_score": ck.get("combined_score"),
            "git_sha": _git_sha(), "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
            "gate": "none" if a.no_gate else "wt", "tta": False, "device": a.device, "split": a.split,
            "n_ok": 0, "failed": [], "sec_per_case": None}
    gate_before = B.WT_CONDITIONAL_GATING
    B.WT_CONDITIONAL_GATING = not a.no_gate
    secs = []
    try:
        for i, f in enumerate(ids, 1):
            t0 = time.perf_counter()
            try:
                raw = torch.load(data / f, map_location="cpu", weights_only=False)
                with torch.no_grad():
                    np.savez_compressed(out / f"{Path(f).stem}.npz", **_predict_case(model, raw, device))
                meta["n_ok"] += 1
                secs.append(time.perf_counter() - t0)
                print(f"[infer] {i}/{len(ids)} {Path(f).stem} {secs[-1]:.1f}s", flush=True)
            except Exception as e:  # recorded in meta.json, surfaced as n_failed by the scorer
                meta["failed"].append({"id": Path(f).stem, "error": f"{type(e).__name__}: {e}"})
                print(f"[infer] {i}/{len(ids)} {Path(f).stem} FAILED {type(e).__name__}: {e}", flush=True)
    finally:
        B.WT_CONDITIONAL_GATING = gate_before
    meta["sec_per_case"] = float(np.mean(secs)) if secs else None
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[infer] ok={meta['n_ok']} failed={len(meta['failed'])} sec/case={meta['sec_per_case']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
