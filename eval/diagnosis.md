# Diagnosis — v18_l4_calib_r2

**Verdict:** 15 high / 18 med / 3 low findings. Top: L02 Logs were produced by pre-fix metric code; L04 Checkpoint floor gate passes with ~zero rare-class Dice; L14 Patch validation disagrees with full-volume validation.

## Run integrity

- log files: train.log, train_resume.log
- metrics rows: epochs 1–8
- last log line: ep9 batch 1
- status file: running (epoch 8/15, updated 2026-12-11T14:02:38Z)

## Official scorecard


ckpt: `results/v18_l4_calib_r2/best_brats_v18.pt` (epoch 8) · pred: `pred_post` · gate: wt · tta: False · scored 39 · failed 0
spacing: 39/39 cases had no spacing in the .pt; assumed 1 mm isotropic

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.385 | 0.200 | 0.000 | 0.385 | 0.000 | 230.154 | 30 | 9 | 0 | 0 | 26 | 0 | 18 | 0.000 |
| NET | 0.150 | 0.150 | 0.117 | 0.092 | 0.074 | 290.903 | 39 | 0 | 0 | 36 | 5 | 159 | 12 | 0.000 |
| CC | 0.769 | 0.471 | 1.000 | 0.769 | 1.000 | 86.308 | 17 | 22 | 0 | 0 | 9 | 0 | 26 | 0.000 |
| ED | 0.821 | 0.417 | 1.000 | 0.821 | 1.000 | 67.128 | 12 | 27 | 0 | 0 | 9 | 0 | 11 | 0.000 |
| TC | 0.161 | 0.161 | 0.130 | 0.097 | 0.071 | 287.026 | 39 | 0 | 0 | 38 | 4 | 158 | 20 | – |
| WT | 0.166 | 0.166 | 0.132 | 0.100 | 0.076 | 286.941 | 39 | 0 | 0 | 38 | 4 | 158 | 19 | – |

### Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00019-000, BraTS-PED-00023-000, BraTS-PED-00029-000, BraTS-PED-00035-000
- NET: BraTS-PED-00014-000, BraTS-PED-00019-000, BraTS-PED-00051-000, BraTS-PED-00078-000, BraTS-PED-00099-000
- CC: BraTS-PED-00019-000, BraTS-PED-00029-000, BraTS-PED-00051-000, BraTS-PED-00073-000, BraTS-PED-00089-000
- ED: BraTS-PED-00019-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00089-000, BraTS-PED-00116-000
- TC: BraTS-PED-00014-000, BraTS-PED-00051-000, BraTS-PED-00078-000, BraTS-PED-00099-000, BraTS-PED-00250-000
- WT: BraTS-PED-00014-000, BraTS-PED-00051-000, BraTS-PED-00078-000, BraTS-PED-00099-000, BraTS-PED-00250-000

### Conventions

- dil_iter: 3
- dil_structure: generate_binary_structure(3,2)
- connectivity: 26
- min_vol_mm3: 50.0
- min_vol_rule: GT lesions with vol_mm3 <= 50 dropped
- nsd_tol_mm: 1.0
- hd95_penalty: 374.0
- both_empty: dice=1, nsd=1, hd95=0
- empty_gt_with_pred: dice=0, nsd=0, hd95=374
- score: sum(lesion dice) / (n_gt_kept + n_fp)
- source: BraTS-2023-Metrics metrics.py PED; 2025 unconfirmed

## Findings by bucket

### EVAL

- **L02** (high) — Logs were produced by pre-fix metric code
  - evidence: no metrics row has key 'full_val_ran' (eps-smoothed Dice, weighted CombScore era)
  - search: `metric_row`, `combined_score`
  - next: Do not compare these logged scores with the official scorecard; stamp git sha in the log.
- **L04** (high) — Checkpoint floor gate passes with ~zero rare-class Dice
  - evidence: floor_ok=true with c1/c3 Dice < 1e-3 at epochs [1, 2, 3, 4, 5, 6, 7, 8]
  - search: `floor_ok`, `MIN_C1_DICE_TO_SAVE`
  - next: Raise the floor (>= 0.01) and select checkpoints by the official scorecard.
- **L14** (high) — Patch validation disagrees with full-volume validation
  - evidence: ep5: full-volume WT 0.807 vs patch WT 0.733
  - search: `validate`, `validate_hd95`
  - next: Trust only full-volume / official scorecard numbers.
- **L06** (med) — HD95 values carried forward, not recomputed
  - evidence: hd95_wt identical with hd95_seconds=0 at epochs [6, 7, 8]
  - search: `metric_row`, `last_hd95`
  - next: Write null when full-volume eval did not run.

### DATA

- **S06:CC** (med) — CC ground truth has many tiny components
  - evidence: 26/35 CC GT components <= 50 mm3
  - search: `PreprocessingScans.py`
  - next: Audit label resampling (label_audit.json); tiny GT fragments are noisy targets.
- **S06:ED** (med) — ED ground truth has many tiny components
  - evidence: 11/20 ED GT components <= 50 mm3
  - search: `PreprocessingScans.py`
  - next: Audit label resampling (label_audit.json); tiny GT fragments are noisy targets.
- **S06:ET** (med) — ET ground truth has many tiny components
  - evidence: 18/44 ET GT components <= 50 mm3
  - search: `PreprocessingScans.py`
  - next: Audit label resampling (label_audit.json); tiny GT fragments are noisy targets.
- **S06:TC** (med) — TC ground truth has many tiny components
  - evidence: 20/62 TC GT components <= 50 mm3
  - search: `PreprocessingScans.py`
  - next: Audit label resampling (label_audit.json); tiny GT fragments are noisy targets.
- **S06:WT** (med) — WT ground truth has many tiny components
  - evidence: 19/61 WT GT components <= 50 mm3
  - search: `PreprocessingScans.py`
  - next: Audit label resampling (label_audit.json); tiny GT fragments are noisy targets.

### LOSS

- **L03:CC** (high) — CC never predicted in any epoch
  - evidence: max c3_dice over 8 epochs = 1.08e-06
  - search: `DualHeadSegLoss._cls_loss_one_scale`, `CLS_CE_WEIGHTS`, `ImprovedBraTSDataset._sample`, `logits_to_probs`
  - next: Check S07 soft signal: never committed (loss/sampling) vs sub-threshold (train longer).
- **L03:ED** (high) — ED never predicted in any epoch
  - evidence: max c4_dice over 8 epochs = 1.59e-06
  - search: `DualHeadSegLoss._cls_loss_one_scale`, `CLS_CE_WEIGHTS`, `ImprovedBraTSDataset._sample`, `logits_to_probs`
  - next: Check S07 soft signal: never committed (loss/sampling) vs sub-threshold (train longer).
- **L03:ET** (high) — ET never predicted in any epoch
  - evidence: max c1_dice over 8 epochs = 3.11e-07
  - search: `DualHeadSegLoss._cls_loss_one_scale`, `CLS_CE_WEIGHTS`, `ImprovedBraTSDataset._sample`, `logits_to_probs`
  - next: Check S07 soft signal: never committed (loss/sampling) vs sub-threshold (train longer).
- **S07:CC** (high) — CC never committed (structural: loss/sampling/capacity)
  - evidence: mean predicted p(CC) inside CC GT over 17 cases = 0.057
  - search: `DualHeadSegLoss`, `CLS_CE_WEIGHTS`, `EPOCHS`
  - next: Change loss weighting or sampling; longer training alone is unlikely to fix it.
- **S07:ED** (high) — ED never committed (structural: loss/sampling/capacity)
  - evidence: mean predicted p(ED) inside ED GT over 12 cases = 0.044
  - search: `DualHeadSegLoss`, `CLS_CE_WEIGHTS`, `EPOCHS`
  - next: Change loss weighting or sampling; longer training alone is unlikely to fix it.
- **S07:ET** (high) — ET never committed (structural: loss/sampling/capacity)
  - evidence: mean predicted p(ET) inside ET GT over 30 cases = 0.067
  - search: `DualHeadSegLoss`, `CLS_CE_WEIGHTS`, `EPOCHS`
  - next: Change loss weighting or sampling; longer training alone is unlikely to fix it.
- **S02:CC** (med) — CC errors are mostly missed lesions
  - evidence: CC FN=9 FP=0
  - search: `CLS_CE_WEIGHTS`, `logits_to_probs`, `ImprovedBraTSDataset._sample`
  - next: Increase recall: class weights, rare-class sampling, gating fix.
- **S02:ED** (med) — ED errors are mostly missed lesions
  - evidence: ED FN=9 FP=0
  - search: `CLS_CE_WEIGHTS`, `logits_to_probs`, `ImprovedBraTSDataset._sample`
  - next: Increase recall: class weights, rare-class sampling, gating fix.
- **S02:ET** (med) — ET errors are mostly missed lesions
  - evidence: ET FN=26 FP=0
  - search: `CLS_CE_WEIGHTS`, `logits_to_probs`, `ImprovedBraTSDataset._sample`
  - next: Increase recall: class weights, rare-class sampling, gating fix.
- **S07:NET** (med) — NET sub-threshold (train longer / calibration)
  - evidence: mean predicted p(NET) inside NET GT over 39 cases = 0.380
  - search: `DualHeadSegLoss`, `CLS_CE_WEIGHTS`, `EPOCHS`
  - next: Train longer or recalibrate; the signal exists but loses the argmax.

### ARCH

- **L12** (med) — WT recall swings between epochs
  - evidence: post-warmup wt_recall range 0.697-0.873
  - search: `logits_to_probs`, `postprocess`
  - next: Compare gated vs ungated predictions (S08).
- **L16** (low) — Decoder features do not separate ET from CC
  - evidence: last EMBED cos(ET, CC) = 0.866 (ReLU features bias cosine high: weak signal)
  - search: `cls_refine`, `UNet3D`
  - next: Re-check after rare classes start being predicted.

### OPTIM

- **L07** (med) — fp16 gradient overflow (gn=INF)
  - evidence: 2 INF skips at epochs [3, 5]
  - search: `_run_optimizer_step`
  - next: Try bf16 autocast; check GradScaler growth.
- **L08** (med) — Repeated gradient-spike skips
  - evidence: 7 non-INF GRAD-GUARD skips
  - search: `INITIAL_LR`, `GRAD_CLIP`, `_run_optimizer_step`
  - next: LR sweep below 1e-3; inspect spike batches.
- **L15** (low) — Validation loss rose while training loss fell
  - evidence: ep5: val_loss +8.3% while seg_loss fell
  - search: `WEIGHT_DECAY`, `IntensityAugmentation`
  - next: Watch for overfitting over more epochs.

### LESION

- **L13** (high) — Small lesions segmented far worse than large
  - evidence: last SizeDice small=0.141 med=0.187 large=0.852
  - search: `ImprovedBraTSDataset._sample`, `MIN_COMPONENT_VOXELS`, `PATCH_SIZE`
  - next: Check S05 detection rate by lesion size; oversample small lesions.
- **S05:CC** (high) — CC small lesions mostly missed
  - evidence: CC detection rate for lesions < 1000 mm3 = 0.00
  - search: `ImprovedBraTSDataset._sample`, `MIN_COMPONENT_VOXELS`, `PATCH_SIZE`
  - next: Oversample small lesions; check postprocess is not deleting them.
- **S05:ED** (high) — ED small lesions mostly missed
  - evidence: ED detection rate for lesions < 1000 mm3 = 0.00
  - search: `ImprovedBraTSDataset._sample`, `MIN_COMPONENT_VOXELS`, `PATCH_SIZE`
  - next: Oversample small lesions; check postprocess is not deleting them.
- **S05:ET** (high) — ET small lesions mostly missed
  - evidence: ET detection rate for lesions < 1000 mm3 = 0.00
  - search: `ImprovedBraTSDataset._sample`, `MIN_COMPONENT_VOXELS`, `PATCH_SIZE`
  - next: Oversample small lesions; check postprocess is not deleting them.
- **S05:NET** (high) — NET small lesions mostly missed
  - evidence: NET detection rate for lesions < 1000 mm3 = 0.00
  - search: `ImprovedBraTSDataset._sample`, `MIN_COMPONENT_VOXELS`, `PATCH_SIZE`
  - next: Oversample small lesions; check postprocess is not deleting them.
- **S03:NET** (med) — NET errors are mostly false-positive lesions
  - evidence: NET FP=159 FN=5
  - search: `postprocess`, `MIN_COMPONENT_VOXELS`
  - next: Sweep per-class minimum component size on val.
- **S03:TC** (med) — TC errors are mostly false-positive lesions
  - evidence: TC FP=158 FN=4
  - search: `postprocess`, `MIN_COMPONENT_VOXELS`
  - next: Sweep per-class minimum component size on val.
- **S03:WT** (med) — WT errors are mostly false-positive lesions
  - evidence: WT FP=158 FN=4
  - search: `postprocess`, `MIN_COMPONENT_VOXELS`
  - next: Sweep per-class minimum component size on val.

### INFRA

- **L01** (high) — Run died without a recorded failure
  - evidence: log reaches ep9 batch 1 but last metrics row is ep8
  - evidence: status says running, last update 86.3 h ago (epoch 8/15)
  - search: `_write_status`
  - next: Add a heartbeat/updated_at check; treat stale 'running' as crashed.
- **L09** (med) — Resume checkpoint grows every epoch
  - evidence: ckpt 3285 -> 17026 MB
  - search: `save_checkpoint`, `hnm_state`
  - next: Keep only model/optimizer/scheduler state in the resume file.
- **L10** (med) — Large non-train/val time per epoch
  - evidence: ep8: 668s of 1500s outside train/val (45%)
  - search: `save_checkpoint`, `_atomic_copy_file`
  - next: Shrink checkpoint; copy to Drive less often.
- **L11** (low) — Aux losses logged but always zero
  - evidence: all Aux values 0 while AuxScale > 0
  - search: `train_epoch`
  - next: Remove dead aux logging so it stops masking real signals.

Rule catalogue and thresholds: docs/EVAL-PLAYBOOK.md
