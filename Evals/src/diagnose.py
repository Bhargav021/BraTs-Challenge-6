"""Map a finished (or crashed) run's training logs and official scorecard to named shortcomings.

    python -m src.diagnose --run-dir R --out-dir O [--scorecard J] [--scorecard-nogate J2]

Reads R/metrics*.jsonl, R/train*.log, R/status*.json and (optionally) scorecard.json from
src/metrics/evaluate.py. Runs the fixed rule catalogue documented in docs/EVAL-PLAYBOOK.md
(L* = training-log rules, S* = scorecard rules) and writes O/diagnosis.md + O/findings.json.
Each finding names a bucket, its evidence, the Bratsv18.py symbols to inspect, and a next step.
"""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

BUCKETS = ("EVAL", "DATA", "LOSS", "ARCH", "OPTIM", "LESION", "INFRA")
SEV = {"high": 0, "med": 1, "low": 2}
WARMUP = 3
CLS_KEYS = {"c1": "ET", "c2": "NET", "c3": "CC", "c4": "ED"}
CLASSES = ("ET", "NET", "CC", "ED")

_RE = {
    "train": re.compile(r"^\[train\] ep=(\d+)\S* batch=(\d+)"),
    "epoch": re.compile(r"EPOCH\s+(\d+)\s+│(?:.*AuxScale=([\d.]+))?"),
    "kv": re.compile(r"(\w+)=([-+]?[\d.]+(?:e[-+]?\d+)?)"),
    "guard": re.compile(r"\[GRAD-GUARD\] ep(\d+): gn=(INF|[\d.]+)"),
    "ckpt": re.compile(r"\[ckpt-local\] ep=(\d+)\s+([\d.]+) MB"),
    "size": re.compile(r"SizeDice small=([\d.]+)\s+med=([\d.]+)\s+large=([\d.]+)"),
    "full_hdr": re.compile(r"\[(?:HD95|FULL-VAL) ep=(\d+)\]"),
    "full_wt": re.compile(r"\[HD95\] WT Dice=([\d.]+)|\[FULL-VAL\] \S*/WT\s.*VoxDice=([\d.]+)"),
    "embed_hdr": re.compile(r"\[EMBED\] ep(\d+)\s+cosine"),
    "embed_row": re.compile(r"^\s+(\S+)\s+((?:[+-]?\d+\.\d+\s*)+)$"),
}


def _parse_log(lines: list) -> tuple:
    """-> (epochs dict, last [train] (epoch, batch) or None) for one log file."""
    ep, cur, full_ep, embed, last = {}, None, None, None, None
    for line in lines:
        if embed:  # rows of an [EMBED] cosine table
            m = _RE["embed_row"].match(line)
            if m:
                embed["rows"].append((m.group(1), [float(v) for v in m.group(2).split()]))
                continue
            names = [n for n, _ in embed["rows"]]
            ep.setdefault(embed["ep"], {})["embed"] = {
                (a, names[j]): vals[j] for a, vals in embed["rows"] for j in range(min(len(vals), len(names)))}
            embed = None
        if m := _RE["train"].match(line):
            last = (int(m.group(1)), int(m.group(2)))
        elif m := _RE["epoch"].search(line):
            cur = int(m.group(1))
            if m.group(2):  # logs before 2026-12-20 only; v18 aux losses are off
                ep.setdefault(cur, {})["aux_scale"] = float(m.group(2))
            else:
                ep.setdefault(cur, {})
        elif line.lstrip().startswith("Aux meta=") and (e := cur or (last and last[0])):
            ep.setdefault(e, {})["aux"] = {k: float(v) for k, v in _RE["kv"].findall(line)}
        elif m := _RE["guard"].search(line):
            e = ep.setdefault(int(m.group(1)), {})
            k = "grad_inf" if m.group(2) == "INF" else "grad_spike"
            e[k] = e.get(k, 0) + 1
        elif m := _RE["ckpt"].search(line):
            ep.setdefault(int(m.group(1)), {})["ckpt_mb"] = float(m.group(2))
        elif (m := _RE["size"].search(line)) and (e := cur or (last and last[0])):
            ep.setdefault(e, {}).setdefault("size_dice", dict(zip(("small", "med", "large"), map(float, m.groups()))))
        elif m := _RE["full_hdr"].search(line):
            full_ep = int(m.group(1))
        elif (m := _RE["full_wt"].search(line)) and full_ep is not None:
            ep.setdefault(full_ep, {})["full_wt"] = float(m.group(1) or m.group(2))
        elif m := _RE["embed_hdr"].search(line):
            embed = {"ep": int(m.group(1)), "rows": []}
    if embed:  # table ran to end of file
        names = [n for n, _ in embed["rows"]]
        ep.setdefault(embed["ep"], {})["embed"] = {
            (a, names[j]): vals[j] for a, vals in embed["rows"] for j in range(min(len(vals), len(names)))}
    return ep, last


def _first_epoch(lines: list) -> int:
    return next((int(m.group(1)) for l in lines if (m := _RE["train"].match(l))), 0)


def load_run(run_dir: "str | Path") -> dict:
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"[diagnose] run dir not found: {run_dir}")
    rows, warnings = {}, []
    for f in sorted(run_dir.glob("metrics*.jsonl")):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a crash often leaves a half-written last line
                warnings.append(f"{f.name}:{i} unparsable line skipped")
                continue
            if "epoch" not in r:
                warnings.append(f"{f.name}:{i} row without epoch skipped")
                continue
            rows[r["epoch"]] = r  # later duplicate epoch wins
    # order logs by the first epoch they train (mtimes do not survive git); later file wins per epoch
    logs = sorted(((p.name, p.read_text(errors="replace").splitlines()) for p in run_dir.glob("train*.log")),
                  key=lambda nl: (_first_epoch(nl[1]), nl[0]))
    epochs, last = {}, None
    for _, lines in logs:
        ep, l = _parse_log(lines)
        for k, e in ep.items():  # later file wins per key; event counters add up (a re-run epoch's
            dst = epochs.setdefault(k, {})  # skips in the crashed attempt still happened)
            for key, v in e.items():
                dst[key] = dst.get(key, 0) + v if key in ("grad_inf", "grad_spike") else v
        last = max(filter(None, (last, l)), default=None)  # furthest point the run reached
    status = None
    for f in run_dir.glob("status*.json"):
        try:
            st = json.loads(f.read_text())
        except json.JSONDecodeError:
            warnings.append(f"{f.name} unparsable, ignored")
            continue
        if status is None or str(st.get("updated_at", "")) > str(status.get("updated_at", "")):
            status = st
    return {"dir": str(run_dir), "log_files": [n for n, _ in logs], "rows": [rows[k] for k in sorted(rows)],
            "epochs": epochs, "last_log": {"epoch": last[0], "batch": last[1]} if last else None,
            "status": status, "warnings": warnings}


def F(id: str, bucket: str, sev: str, title: str, evidence: list, search: list, next_: str) -> dict:
    return {"id": id, "bucket": bucket, "severity": sev, "title": title,
            "evidence": evidence, "search": search, "next": next_}


# ── L*: training-log rules ────────────────────────────────────────────────────────────────────
def l01_run_incomplete(c: dict) -> list:
    run, rows, out = c["run"], c["run"]["rows"], []
    last_row = rows[-1]["epoch"] if rows else 0
    ll, st = run["last_log"], run["status"]
    ev = []
    if ll and ll["epoch"] > last_row:
        ev.append(f"log reaches ep{ll['epoch']} batch {ll['batch']} but last metrics row is ep{last_row}")
    ep_s = [r["epoch_seconds"] for r in rows if r.get("epoch_seconds")]
    if st and st.get("status") == "running" and ep_s and st.get("updated_at"):
        ts = datetime.fromisoformat(str(st["updated_at"]).replace("Z", "+00:00"))
        ts = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)  # naive timestamps are UTC
        age = (c["now"] - ts).total_seconds()
        if age > 2 * max(ep_s):
            ev.append(f"status says running, last update {age / 3600:.1f} h ago (epoch {st.get('epoch')}/{st.get('total_epochs')})")
    if ev:
        out.append(F("L01", "INFRA", "high", "Run died without a recorded failure", ev, ["_write_status"],
                     "Add a heartbeat/updated_at check; treat stale 'running' as crashed."))
    return out


def l02_code_mismatch(c: dict) -> list:
    rows = c["run"]["rows"]
    if rows and not any("full_val_ran" in r for r in rows):
        return [F("L02", "EVAL", "high", "Logs were produced by pre-fix metric code",
                  ["no metrics row has key 'full_val_ran' (eps-smoothed Dice, weighted CombScore era)"],
                  ["metric_row", "combined_score"],
                  "Do not compare these logged scores with the official scorecard; stamp git sha in the log.")]
    return []


def l03_class_never_predicted(c: dict) -> list:
    rows, out = c["run"]["rows"], []
    for k, name in CLS_KEYS.items():
        vals = [r[f"{k}_dice"] for r in rows if r.get(f"{k}_dice", -1) >= -0.5]  # -1 = class absent from val
        if vals and max(vals) < 1e-3:
            out.append(F(f"L03:{name}", "LOSS", "high", f"{name} never predicted in any epoch",
                         [f"max {k}_dice over {len(vals)} epochs = {max(vals):.2e}"],
                         ["DualHeadSegLoss._cls_loss_one_scale", "CLS_CE_WEIGHTS", "ImprovedBraTSDataset._sample",
                          "logits_to_probs"],
                         "Check S07 soft signal: never committed (loss/sampling) vs sub-threshold (train longer)."))
    return out


def l04_floor_fooled(c: dict) -> list:
    bad = [r["epoch"] for r in c["run"]["rows"]
           if r.get("floor_ok") and min(v if v >= -0.5 else 1 for v in (r.get("c1_dice", 1), r.get("c3_dice", 1))) < 1e-3]
    if bad:
        return [F("L04", "EVAL", "high", "Checkpoint floor gate passes with ~zero rare-class Dice",
                  [f"floor_ok=true with c1/c3 Dice < 1e-3 at epochs {bad}"], ["floor_ok", "MIN_C1_DICE_TO_SAVE"],
                  "Raise the floor (>= 0.01) and select checkpoints by the official scorecard.")]
    return []


def l06_hd95_stale(c: dict) -> list:
    rows = c["run"]["rows"]
    stale = [b["epoch"] for a, b in zip(rows, rows[1:])
             if b.get("hd95_seconds") == 0 and b.get("hd95_wt", -1) not in (-1, None) and b.get("hd95_wt") == a.get("hd95_wt")]
    if stale:  # >= 2 consecutive rows with the same value and no HD95 compute time
        return [F("L06", "EVAL", "med", "HD95 values carried forward, not recomputed",
                  [f"hd95_wt identical with hd95_seconds=0 at epochs {stale}"], ["metric_row", "last_hd95"],
                  "Write null when full-volume eval did not run.")]
    return []


def _ep_sum(c, key):
    return sum(e.get(key, 0) for e in c["run"]["epochs"].values())


def l07_amp_overflow(c: dict) -> list:
    n = _ep_sum(c, "grad_inf")
    if n >= 1:
        eps = sorted(k for k, e in c["run"]["epochs"].items() if e.get("grad_inf"))
        return [F("L07", "OPTIM", "med", "fp16 gradient overflow (gn=INF)", [f"{n} INF skips at epochs {eps}"],
                  ["_run_optimizer_step"], "Try bf16 autocast; check GradScaler growth.")]
    return []


def l08_grad_spikes(c: dict) -> list:
    n = _ep_sum(c, "grad_spike")
    if n >= 3:
        return [F("L08", "OPTIM", "med", "Repeated gradient-spike skips", [f"{n} non-INF GRAD-GUARD skips"],
                  ["INITIAL_LR", "GRAD_CLIP", "_run_optimizer_step"], "LR sweep below 1e-3; inspect spike batches.")]
    return []


def l09_ckpt_bloat(c: dict) -> list:
    mb = [e["ckpt_mb"] for _, e in sorted(c["run"]["epochs"].items()) if "ckpt_mb" in e]
    if mb and (mb[-1] / mb[0] > 2 or mb[-1] > 1000):
        return [F("L09", "INFRA", "med", "Resume checkpoint grows every epoch", [f"ckpt {mb[0]:.0f} -> {mb[-1]:.0f} MB"],
                  ["save_checkpoint", "hnm_state"], "Keep only model/optimizer/scheduler state in the resume file.")]
    return []


def l10_epoch_overhead(c: dict) -> list:
    rows = c["run"]["rows"]
    if rows and rows[-1].get("epoch_seconds"):
        r = rows[-1]
        oh = r["epoch_seconds"] - r.get("train_seconds", 0) - r.get("val_seconds", 0) - r.get("hd95_seconds", 0)
        if oh / r["epoch_seconds"] > 0.3:
            return [F("L10", "INFRA", "med", "Large non-train/val time per epoch",
                      [f"ep{r['epoch']}: {oh:.0f}s of {r['epoch_seconds']:.0f}s outside train/val ({oh / r['epoch_seconds']:.0%})"],
                      ["save_checkpoint", "_atomic_copy_file"], "Shrink checkpoint; copy to Drive less often.")]
    return []


def l11_dead_aux(c: dict) -> list:
    eps = c["run"]["epochs"].values()
    aux = [v for e in eps for v in e.get("aux", {}).values()]
    if aux and not any(aux) and any(e.get("aux_scale", 0) > 0 for e in eps):
        return [F("L11", "INFRA", "low", "Aux losses logged but always zero", ["all Aux values 0 while AuxScale > 0"],
                  ["train_epoch"], "Remove dead aux logging so it stops masking real signals.")]
    return []


def l12_wt_recall_swing(c: dict) -> list:
    v = [r["wt_recall"] for r in c["run"]["rows"] if r["epoch"] > WARMUP and r.get("wt_recall", -1) >= -0.5]
    if len(v) >= 2 and max(v) - min(v) > 0.15:
        return [F("L12", "ARCH", "med", "WT recall swings between epochs",
                  [f"post-warmup wt_recall range {min(v):.3f}-{max(v):.3f}"], ["logits_to_probs", "postprocess"],
                  "Compare gated vs ungated predictions (S08).")]
    return []


def l13_small_lesions(c: dict) -> list:
    sd = [e["size_dice"] for _, e in sorted(c["run"]["epochs"].items()) if "size_dice" in e]
    if sd and sd[-1]["large"] - sd[-1]["small"] > 0.5:
        return [F("L13", "LESION", "high", "Small lesions segmented far worse than large",
                  [f"last SizeDice small={sd[-1]['small']:.3f} med={sd[-1]['med']:.3f} large={sd[-1]['large']:.3f}"],
                  ["ImprovedBraTSDataset._sample", "MIN_COMPONENT_VOXELS", "PATCH_SIZE"],
                  "Check S05 detection rate by lesion size; oversample small lesions.")]
    return []


def l14_patch_vs_full(c: dict) -> list:
    rows = {r["epoch"]: r for r in c["run"]["rows"]}
    ev = [f"ep{k}: full-volume WT {e['full_wt']:.3f} vs patch WT {rows[k]['raw_wt']:.3f}"
          for k, e in sorted(c["run"]["epochs"].items())
          if "full_wt" in e and k in rows and abs(e["full_wt"] - rows[k].get("raw_wt", e["full_wt"])) > 0.05]
    if ev:
        return [F("L14", "EVAL", "high", "Patch validation disagrees with full-volume validation", ev,
                  ["validate", "validate_hd95"], "Trust only full-volume / official scorecard numbers.")]
    return []


def l15_val_divergence(c: dict) -> list:
    rows = c["run"]["rows"]
    ev = [f"ep{b['epoch']}: val_loss +{b['val_loss'] / a['val_loss'] - 1:.1%} while seg_loss fell"
          for a, b in zip(rows, rows[1:]) if b["epoch"] > WARMUP
          and all(k in r for r in (a, b) for k in ("val_loss", "seg_loss")) and a["val_loss"] > 0
          and b["val_loss"] > 1.05 * a["val_loss"] and b["seg_loss"] < a["seg_loss"]]
    if ev:
        return [F("L15", "OPTIM", "low", "Validation loss rose while training loss fell", ev,
                  ["WEIGHT_DECAY", "IntensityAugmentation"], "Watch for overfitting over more epochs.")]
    return []


def l16_feature_collapse(c: dict) -> list:
    emb = [e["embed"] for _, e in sorted(c["run"]["epochs"].items()) if e.get("embed")]
    if emb:
        cos = next((v for (a, b), v in emb[-1].items() if a.startswith("ET") and b.startswith("CC")), None)
        if cos is not None and cos > 0.8:
            return [F("L16", "ARCH", "low", "Decoder features do not separate ET from CC",
                      [f"last EMBED cos(ET, CC) = {cos:.3f} (ReLU features bias cosine high: weak signal)"],
                      ["cls_refine", "UNet3D"], "Re-check after rare classes start being predicted.")]
    return []


# ── S*: official-scorecard rules ──────────────────────────────────────────────────────────────
def _regions(c):
    return c["sc"]["regions"].items() if c["sc"] else ()


def s00_never_detected(c: dict) -> list:
    # empty-empty cases score 1.0, so a class with TP 0 can still show a high Dice mean
    return [F(f"S00:{r}", "LOSS", "high", f"{r} never detected: TP 0 against {v['n_gt_lesions']} kept GT lesions",
              [f"{r} TP=0 FN={v['n_fn']}; Dice mean {v['dice_mean']:.3f} is credit for empty cases only"],
              ["CLS_CE_WEIGHTS", "DualHeadSegLoss._cls_loss_one_scale", "ImprovedBraTSDataset._sample"],
              "Ignore this region's Dice mean; the class is not learned.")
            for r, v in _regions(c) if v["n_tp"] == 0 and v["n_gt_lesions"] > 0]


def s01_region_zero(c: dict) -> list:
    return [F(f"S01:{r}", "LOSS", "high", f"{r} lesion Dice ~0 where present",
              [f"{r} mean lesion Dice over {v['n_gt_present']} GT-present cases = {v['dice_mean_present']:.3f}"],
              ["CLS_CE_WEIGHTS", "DualHeadSegLoss._cls_loss_one_scale", "ImprovedBraTSDataset._sample"],
              "Read with S07 to decide loss/sampling vs longer training.")
            for r, v in _regions(c) if v["n_gt_present"] > 0 and v.get("dice_mean_present") is not None
            and v["dice_mean_present"] < 0.05]


def s02_fn_dominant(c: dict) -> list:
    return [F(f"S02:{r}", "LOSS", "med", f"{r} errors are mostly missed lesions",
              [f"{r} FN={v['n_fn']} FP={v['n_fp']}"], ["CLS_CE_WEIGHTS", "logits_to_probs", "ImprovedBraTSDataset._sample"],
              "Increase recall: class weights, rare-class sampling, gating fix.")
            for r, v in _regions(c) if v["n_fn"] > 0 and v["n_fn"] > 2 * v["n_fp"]]


def s03_fp_dominant(c: dict) -> list:
    return [F(f"S03:{r}", "LESION", "med", f"{r} errors are mostly false-positive lesions",
              [f"{r} FP={v['n_fp']} FN={v['n_fn']}"], ["postprocess", "MIN_COMPONENT_VOXELS"],
              "Sweep per-class minimum component size on val.")
            for r, v in _regions(c) if v["n_fp"] > 0 and v["n_fp"] > 2 * v["n_fn"]]


def s04_empty_hallucination(c: dict) -> list:
    return [F(f"S04:{r}", "LESION", "med", f"{r} predicted in cases where it is absent",
              [f"{v['n_empty_gt_fp']} cases with empty GT but predicted {r}"], ["postprocess", "remove_small"],
              "Add presence filtering for this class (size or confidence threshold).")
            for r, v in _regions(c) if v["n_empty_gt_fp"] >= 1]


def s05_small_miss(c: dict) -> list:
    return [F(f"S05:{r}", "LESION", "high", f"{r} small lesions mostly missed",
              [f"{r} detection rate for lesions < 1000 mm3 = {v['small_detect_rate']:.2f}"],
              ["ImprovedBraTSDataset._sample", "MIN_COMPONENT_VOXELS", "PATCH_SIZE"],
              "Oversample small lesions; check postprocess is not deleting them.")
            for r, v in _regions(c) if v.get("small_detect_rate") is not None and v["small_detect_rate"] < 0.5]


def s06_label_noise(c: dict) -> list:
    out = []
    for r, v in _regions(c):
        tot = v["n_gt_lesions"] + v["n_gt_tiny"]
        if tot and v["n_gt_tiny"] / tot > 0.3:
            out.append(F(f"S06:{r}", "DATA", "med", f"{r} ground truth has many tiny components",
                         [f"{v['n_gt_tiny']}/{tot} {r} GT lesions <= 10 mm3 (dropped by the scorer)"], ["src/data/preprocess.py", "legacy/preprocessing/PreprocessingScans.py"],
                         "Audit label resampling (label_audit.json); tiny GT fragments are noisy targets."))
    return out


def s07_soft_signal(c: dict) -> list:
    if not c["sc"]:
        return []
    out = []
    for cls in CLASSES:
        v = [cs["soft"]["mean_in_gt"][cls] for cs in c["sc"]["cases"].values()
             if cs.get("soft") and cs["soft"]["mean_in_gt"].get(cls) is not None]
        if not v:
            continue
        m = sum(v) / len(v)
        if m < 0.2:
            title, nxt = "never committed (structural: loss/sampling/capacity)", "Change loss weighting or sampling; longer training alone is unlikely to fix it."
        elif m < 0.5:
            title, nxt = "sub-threshold (train longer / calibration)", "Train longer or recalibrate; the signal exists but loses the argmax."
        else:
            continue
        out.append(F(f"S07:{cls}", "LOSS", "high" if m < 0.2 else "med", f"{cls} {title}",
                     [f"mean predicted p({cls}) inside {cls} GT over {len(v)} cases = {m:.3f}"],
                     ["DualHeadSegLoss", "CLS_CE_WEIGHTS", "EPOCHS"], nxt))
    return out


def s08_gating_cost(c: dict) -> list:
    if not (c["sc"] and c["nogate"]):
        return []
    g, u = set(c["sc"].get("cases", {})), set(c["nogate"].get("cases", {}))
    note = [] if g == u else [f"case sets differ (gated {len(g)}, ungated {len(u)}): compare failed lists before trusting"]
    return [F(f"S08:{r}", "ARCH", "high", f"WT gating costs {r} Dice",
              [f"{r} dice_mean ungated {c['nogate']['regions'][r]['dice_mean']:.3f} vs gated {v['dice_mean']:.3f}", *note],
              ["logits_to_probs", "WT_CONDITIONAL_GATING"], "Fix the gated background formula (bg = cls_bg or gate fg only).")
            for r, v in _regions(c) if r in c["nogate"]["regions"]
            and c["nogate"]["regions"][r]["dice_mean"] - v["dice_mean"] > 0.02]


def s09_boundary(c: dict) -> list:
    wt = c["sc"]["regions"].get("WT") if c["sc"] else None
    if wt and wt["dice_mean"] - wt["nsd_mean"] > 0.15:
        return [F("S09", "LESION", "med", "WT boundaries are poor relative to overlap",
                  [f"WT dice {wt['dice_mean']:.3f} vs NSD {wt['nsd_mean']:.3f}"], ["_wt_loss", "postprocess"],
                  "Inspect boundary errors in worst5 cases; consider boundary-aware loss.")]
    return []


RULES = [l01_run_incomplete, l02_code_mismatch, l03_class_never_predicted, l04_floor_fooled, l06_hd95_stale,
         l07_amp_overflow, l08_grad_spikes, l09_ckpt_bloat, l10_epoch_overhead, l11_dead_aux, l12_wt_recall_swing,
         l13_small_lesions, l14_patch_vs_full, l15_val_divergence, l16_feature_collapse,
         s00_never_detected, s01_region_zero, s02_fn_dominant, s03_fp_dominant, s04_empty_hallucination, s05_small_miss,
         s06_label_noise, s07_soft_signal, s08_gating_cost, s09_boundary]


def diagnose(run_dir: "str | Path", scorecard: "dict | None" = None, scorecard_nogate: "dict | None" = None,
             now: "datetime | None" = None) -> list:
    for sc in (scorecard, scorecard_nogate):  # S* rules read 2025 fields; strict has its own "Where it fails"
        if sc and sc["meta"].get("rules") == "strict":
            raise SystemExit("[diagnose] pass scorecard_brats2025.json; the strict scorecard reports its failures itself")
    c = {"run": load_run(run_dir), "sc": scorecard, "nogate": scorecard_nogate,
         "now": now or datetime.now(timezone.utc)}
    found = [f for rule in RULES for f in rule(c)]
    return sorted(found, key=lambda f: (BUCKETS.index(f["bucket"]), SEV[f["severity"]], f["id"]))


def render_md(run: dict, scorecard: "dict | None", findings: list) -> str:
    rows = run["rows"]
    n = {s: sum(f["severity"] == s for f in findings) for s in SEV}
    top = "; ".join(f"{f['id']} {f['title']}" for f in sorted(findings, key=lambda f: SEV[f["severity"]])[:3])
    L = [f"# Diagnosis — {Path(run['dir']).name}", "",
         f"**Verdict:** {n['high']} high / {n['med']} med / {n['low']} low findings. Top: {top or 'none'}.", "",
         "## Run integrity", "", f"- log files: {', '.join(run['log_files']) or 'none'}",
         f"- metrics rows: epochs {rows[0]['epoch']}–{rows[-1]['epoch']}" if rows else "- no metrics jsonl found",
         f"- last log line: ep{run['last_log']['epoch']} batch {run['last_log']['batch']}" if run["last_log"] else "- no [train] lines",
         f"- status file: {run['status'].get('status')} (epoch {run['status'].get('epoch')}/{run['status'].get('total_epochs')}, "
         f"updated {run['status'].get('updated_at')})" if run["status"] else "- no status file",
         *[f"- warning: {w}" for w in run.get("warnings", [])],
         "", "## Official scorecard", ""]
    if scorecard:
        from src.metrics.evaluate import render_md as scorecard_md  # numpy/scipy only needed here
        L += [l.replace("## ", "### ", 1) if l.startswith("## ") else l for l in scorecard_md(scorecard).splitlines()[1:]]
    else:
        L.append("Not provided — run `python -m src.metrics.evaluate` first; only training-log rules (L*) ran.")
    L += ["", "## Findings by bucket", ""]
    for b in BUCKETS:
        fs = [f for f in findings if f["bucket"] == b]
        if not fs:
            continue
        L += [f"### {b}", ""]
        for f in fs:
            L.append(f"- **{f['id']}** ({f['severity']}) — {f['title']}")
            L += [f"  - evidence: {e}" for e in f["evidence"]]
            L.append("  - search: " + ", ".join(f"`{s}`" for s in f["search"]))
            L.append(f"  - next: {f['next']}")
        L.append("")
    L.append("Rule catalogue and thresholds: docs/EVAL-PLAYBOOK.md")
    return "\n".join(L) + "\n"


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scorecard")
    ap.add_argument("--scorecard-nogate")
    a = ap.parse_args(argv)
    sc = json.loads(Path(a.scorecard).read_text()) if a.scorecard else None
    ng = json.loads(Path(a.scorecard_nogate).read_text()) if a.scorecard_nogate else None
    findings = diagnose(a.run_dir, sc, ng)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "findings.json").write_text(json.dumps(findings, indent=1))
    (out / "diagnosis.md").write_text(render_md(load_run(a.run_dir), sc, findings))
    print(f"[diagnose] {len(findings)} findings -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
