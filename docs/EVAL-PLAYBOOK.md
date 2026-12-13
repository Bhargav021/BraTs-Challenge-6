# Evaluation playbook: from scorecard and logs to what to fix

How a finished run is judged, and how each symptom maps to a place in the training
procedure or the architecture. Run it with `/evaluate-run <run_dir>`
(`.claude/skills/evaluate-run/SKILL.md`). The rules below are implemented in
`src/diagnose.py`; thresholds here and there must match.

## Where numbers come from

| Source | What it is | Use it for |
|---|---|---|
| `scorecard.json` (`src/metrics/evaluate.py`) | Official-style lesion-wise Dice / NSD / HD95, six regions, full volumes | The only numbers to report (CLAUDE.md rule 4) |
| `metrics_*.jsonl`, `train*.log` (training script) | Patch-level proxies, timings, optimizer events | Explaining *why* a scorecard looks the way it does |

Training-time Dice is a proxy: it runs on 128³ crops, and in runs before the v18 metric
fixes it was eps-smoothed (a class that is never predicted reads ~1e-7, not 0).

## Buckets

Fix in this order: a finding in an earlier bucket can make later ones meaningless.

- **EVAL**: the measurement itself is wrong or misleading (selection gate, stale values, patch bias).
- **DATA**: the targets are wrong or noisy (label fragments, resampling artifacts).
- **LOSS**: a class does not get learned (class weights, sampling, loss terms).
- **ARCH**: the model structure blocks a prediction (gating, head capacity, feature collapse).
- **OPTIM**: training dynamics (overflow, spikes, LR, overfitting).
- **LESION**: lesion-level detection and post-processing (small lesions, FP components, boundaries).
- **INFRA**: run mechanics (crash detection, checkpoint size, log hygiene).

## Rule catalogue

`search` names are symbols in `codebase/Bratsv18.py` (a test keeps them honest).
v18 evidence = `v18_l4_calib_r1`, epochs 1–8 (the test fixture).

### Training-log rules (L*)

| ID | Bucket | Sev | Fires when | Signal | v18 evidence | Search | Next |
|---|---|---|---|---|---|---|---|
| L01 | INFRA | high | log has a `[train]` line for an epoch past the last jsonl epoch, or status "running" and stale > 2× max epoch_seconds | run death not recorded | log ends ep9 batch 1; status "running" | `_write_status` | heartbeat; treat stale as crashed |
| L02 | EVAL | high | no jsonl row has `full_val_ran` | logs from pre-fix metric code | all 8 rows | `metric_row`, `combined_score` | don't compare with scorecard; stamp git sha |
| L03 | LOSS | high | max over epochs of `cK_dice` < 1e-3 (per class, c1..c4 = ET, NET, CC, ED) | class never predicted | ET, CC, ED: ~1e-6 all epochs | `DualHeadSegLoss._cls_loss_one_scale`, `CLS_CE_WEIGHTS`, `ImprovedBraTSDataset._sample`, `logits_to_probs` | read S07 next |
| L04 | EVAL | high | `floor_ok` true while min(c1, c3 Dice) < 1e-3 | checkpoint gate fooled | every epoch | `floor_ok`, `MIN_C1_DICE_TO_SAVE` | floor ≥ 0.01; select by scorecard |
| L06 | EVAL | med | ≥ 2 consecutive rows with equal `hd95_wt` ≠ -1 and `hd95_seconds` = 0 | HD95 carried forward | ep6–8 = ep5 value | `metric_row`, `last_hd95` | write null when not run |
| L07 | OPTIM | med | ≥ 1 `[GRAD-GUARD] gn=INF` | fp16 overflow | ep3, ep5 | `_run_optimizer_step` | bf16 autocast |
| L08 | OPTIM | med | ≥ 3 non-INF GRAD-GUARD skips | gradient spikes | 7 skips, gn 11–24.6 | `INITIAL_LR`, `GRAD_CLIP`, `_run_optimizer_step` | LR sweep |
| L09 | INFRA | med | ckpt_mb last/first > 2 or last > 1000 | resume checkpoint bloat | 3285 → 17026 MB | `save_checkpoint`, `hnm_state` | model/optim/sched only |
| L10 | INFRA | med | last row (epoch − train − val − hd95)/epoch > 0.3 | time lost outside train/val | ep8: 45% | `save_checkpoint`, `_atomic_copy_file` | smaller ckpt, rarer Drive copy |
| L11 | INFRA | low | all Aux values 0 while AuxScale > 0 | dead aux logging | every epoch | `train_epoch` | remove |
| L12 | ARCH | med | post-warmup (epoch > 3) `wt_recall` range > 0.15 | recall/precision swing | 0.697–0.873 | `logits_to_probs`, `postprocess` | S08 gating A/B |
| L13 | LESION | high | last SizeDice large − small > 0.5 | small lesions fail | 0.852 vs 0.141 | `ImprovedBraTSDataset._sample`, `MIN_COMPONENT_VOXELS`, `PATCH_SIZE` | S05 |
| L14 | EVAL | high | \|full-volume WT − patch WT\| > 0.05 | patch validation biased | ep5: 0.807 vs 0.733 | `validate`, `validate_hd95` | trust scorecard only |
| L15 | OPTIM | low | post-warmup val_loss up > 5% while seg_loss down | early overfit signal | ep5 +8.3% | `WEIGHT_DECAY`, `IntensityAugmentation` | watch |
| L16 | ARCH | low | last EMBED cos(ET, CC) > 0.8 | features don't separate | ep6: 0.866 | `cls_refine`, `UNet3D` | weak signal (ReLU biases cosine up) |

### Scorecard rules (S*)

| ID | Bucket | Sev | Fires when (per region unless noted) | Signal | Search | Next |
|---|---|---|---|---|---|---|
| S01 | LOSS | high | `n_gt_present` > 0 and `dice_mean_present` < 0.05 | region ~0 where it exists | `CLS_CE_WEIGHTS`, `DualHeadSegLoss._cls_loss_one_scale`, `ImprovedBraTSDataset._sample` | read with S07 |
| S02 | LOSS | med | n_fn > 0 and n_fn > 2·n_fp | misses dominate | `CLS_CE_WEIGHTS`, `logits_to_probs`, `ImprovedBraTSDataset._sample` | raise recall |
| S03 | LESION | med | n_fp > 0 and n_fp > 2·n_fn | FP lesions dominate | `postprocess`, `MIN_COMPONENT_VOXELS` | sweep min component size on val |
| S04 | LESION | med | `n_empty_gt_fp` ≥ 1 | predicted where absent | `postprocess`, `remove_small` | presence filtering |
| S05 | LESION | high | `small_detect_rate` (< 1000 mm³) < 0.5 | small lesions missed | `ImprovedBraTSDataset._sample`, `MIN_COMPONENT_VOXELS`, `PATCH_SIZE` | oversample small lesions |
| S06 | DATA | med | n_gt_tiny / (n_gt_lesions + n_gt_tiny) > 0.3 | GT full of ≤ 50 mm³ fragments | `PreprocessingScans.py` | audit label resampling (`label_audit.json`) |
| S07 | LOSS | high/med | per class, mean over cases of p(class) inside its GT: < 0.2 high, 0.2–0.5 med | how close the model is | `DualHeadSegLoss`, `CLS_CE_WEIGHTS`, `EPOCHS` | see below |
| S08 | ARCH | high | ungated dice_mean − gated dice_mean > 0.02 | WT gating costs Dice | `logits_to_probs`, `WT_CONDITIONAL_GATING` | fix gated bg formula |
| S09 | LESION | med | WT dice_mean − nsd_mean > 0.15 (WT only) | poor boundaries | `_wt_loss`, `postprocess` | boundary errors in worst5 |

## Reading S07 against S01: undertrained or structurally blocked?

S01 says a region scores ~0. S07 says how much probability the model puts on that class
inside its own ground truth, averaged over cases:

- **< 0.2, "never committed"**: the class head barely moves for this class. More epochs
  will not fix it on their own. Look at the LOSS bucket first: class weights, whether the
  sampler ever targets this class (v18: ED is never a rare target), and whether the Dice
  term sees it. Then ARCH (gating, head capacity).
- **0.2–0.5, "sub-threshold"**: the signal exists but loses the argmax to NET or
  background. Longer training, calibration, or a per-class decision threshold may be
  enough. Check S08 too: the v18 gating formula suppresses foreground where the WT head
  is unsure.
- **≥ 0.5 with S01 still firing**: probability is there but the label map is wrong:
  look at post-processing (S03/S04) and the region mapping.

## Scorer conventions (src/metrics/evaluate.py)

Source: BraTS-2023-Metrics `metrics.py`, PED entry. BraTS 2025 values unconfirmed (see
`docs/OPEN-QUESTIONS.md`).

- Regions: ET=1, NET=2, CC=3, ED=4, TC=1+2+3, WT=1+2+3+4.
- GT components grouped by a 3-iteration dilation (`generate_binary_structure(3,2)`), 26-connectivity.
- GT lesions ≤ 50 mm³ dropped (counted as `n_gt_tiny`); predictions touching them are not FP.
- Predicted components overlapping a dilated GT lesion are matched (many-to-one allowed);
  the rest are FP lesions.
- Case score = Σ lesion Dice / (kept GT lesions + FP lesions). NSD at 1.0 mm the same way.
  HD95 penalty 374 for misses and FPs.
- Both empty → 1 / 1 / 0. Empty GT with a prediction → 0 / 0 / 374.
- `dice_mean` is the official-style mean (both-empty cases count as 1). `dice_mean_present`
  averages only cases where the region exists: use it to see whether a rare class is
  learned, because the official mean hides a class that is never predicted.

## Adding a rule

Add a function to `RULES` in `src/diagnose.py`, a row here, and a test in
`tests/test_diagnose.py` that fires it on a fixture. Keep `search` to symbols that exist in
the training script.
