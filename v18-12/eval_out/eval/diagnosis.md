# Diagnosis — v18-12

**Verdict:** 6 high / 17 med / 0 low findings. Top: S07:CC CC never committed (structural: loss/sampling/capacity); S07:ED ED never committed (structural: loss/sampling/capacity); S05:CC CC small lesions mostly missed.

## Run integrity

- log files: none
- metrics rows: epochs 1–11
- no [train] lines
- status file: running (epoch 11/15, updated 2026-12-13T05:13:41Z)

## Official scorecard


ckpt: `results/v18-12/resume_checkpoint_v18.pt` (epoch 11) · pred: `pred_post` · gate: wt · tta: False · scored 39 · failed 0
spacing: 39/39 cases had no spacing in the .pt; assumed 1 mm isotropic

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.249 | 0.290 | 0.096 | 0.209 | 0.096 | 204.896 | 30 | 1 | 8 | 21 | 5 | 67 | 18 | 0.400 |
| NET | 0.544 | 0.544 | 0.553 | 0.420 | 0.383 | 116.851 | 39 | 0 | 0 | 40 | 1 | 47 | 12 | 1.000 |
| CC | 0.487 | 0.235 | 0.001 | 0.487 | 0.004 | 188.191 | 17 | 15 | 7 | 3 | 6 | 160 | 26 | 0.000 |
| ED | 0.709 | 0.470 | 1.000 | 0.705 | 1.000 | 92.851 | 12 | 22 | 5 | 6 | 3 | 25 | 11 | 0.000 |
| TC | 0.603 | 0.603 | 0.635 | 0.449 | 0.430 | 111.326 | 39 | 0 | 0 | 40 | 2 | 36 | 20 | – |
| WT | 0.638 | 0.638 | 0.820 | 0.471 | 0.438 | 98.088 | 39 | 0 | 0 | 40 | 2 | 26 | 19 | – |

### Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00072-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00008-000, BraTS-PED-00038-000, BraTS-PED-00065-000
- CC: BraTS-PED-00023-000, BraTS-PED-00029-000, BraTS-PED-00035-000, BraTS-PED-00051-000, BraTS-PED-00060-000
- ED: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00150-000
- TC: BraTS-PED-00019-000, BraTS-PED-00008-000, BraTS-PED-00207-000, BraTS-PED-00189-000, BraTS-PED-00065-000
- WT: BraTS-PED-00008-000, BraTS-PED-00207-000, BraTS-PED-00189-000, BraTS-PED-00065-000, BraTS-PED-00099-000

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

- **L06** (med) — HD95 values carried forward, not recomputed
  - evidence: hd95_wt identical with hd95_seconds=0 at epochs [2, 4, 5, 7, 8, 10, 11]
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

- **S07:CC** (high) — CC never committed (structural: loss/sampling/capacity)
  - evidence: mean predicted p(CC) inside CC GT over 17 cases = 0.085
  - search: `DualHeadSegLoss`, `CLS_CE_WEIGHTS`, `EPOCHS`
  - next: Change loss weighting or sampling; longer training alone is unlikely to fix it.
- **S07:ED** (high) — ED never committed (structural: loss/sampling/capacity)
  - evidence: mean predicted p(ED) inside ED GT over 12 cases = 0.144
  - search: `DualHeadSegLoss`, `CLS_CE_WEIGHTS`, `EPOCHS`
  - next: Change loss weighting or sampling; longer training alone is unlikely to fix it.
- **S07:ET** (med) — ET sub-threshold (train longer / calibration)
  - evidence: mean predicted p(ET) inside ET GT over 30 cases = 0.299
  - search: `DualHeadSegLoss`, `CLS_CE_WEIGHTS`, `EPOCHS`
  - next: Train longer or recalibrate; the signal exists but loses the argmax.

### LESION

- **S05:CC** (high) — CC small lesions mostly missed
  - evidence: CC detection rate for lesions < 1000 mm3 = 0.00
  - search: `ImprovedBraTSDataset._sample`, `MIN_COMPONENT_VOXELS`, `PATCH_SIZE`
  - next: Oversample small lesions; check postprocess is not deleting them.
- **S05:ED** (high) — ED small lesions mostly missed
  - evidence: ED detection rate for lesions < 1000 mm3 = 0.00
  - search: `ImprovedBraTSDataset._sample`, `MIN_COMPONENT_VOXELS`, `PATCH_SIZE`
  - next: Oversample small lesions; check postprocess is not deleting them.
- **S05:ET** (high) — ET small lesions mostly missed
  - evidence: ET detection rate for lesions < 1000 mm3 = 0.40
  - search: `ImprovedBraTSDataset._sample`, `MIN_COMPONENT_VOXELS`, `PATCH_SIZE`
  - next: Oversample small lesions; check postprocess is not deleting them.
- **S03:CC** (med) — CC errors are mostly false-positive lesions
  - evidence: CC FP=160 FN=6
  - search: `postprocess`, `MIN_COMPONENT_VOXELS`
  - next: Sweep per-class minimum component size on val.
- **S03:ED** (med) — ED errors are mostly false-positive lesions
  - evidence: ED FP=25 FN=3
  - search: `postprocess`, `MIN_COMPONENT_VOXELS`
  - next: Sweep per-class minimum component size on val.
- **S03:ET** (med) — ET errors are mostly false-positive lesions
  - evidence: ET FP=67 FN=5
  - search: `postprocess`, `MIN_COMPONENT_VOXELS`
  - next: Sweep per-class minimum component size on val.
- **S03:NET** (med) — NET errors are mostly false-positive lesions
  - evidence: NET FP=47 FN=1
  - search: `postprocess`, `MIN_COMPONENT_VOXELS`
  - next: Sweep per-class minimum component size on val.
- **S03:TC** (med) — TC errors are mostly false-positive lesions
  - evidence: TC FP=36 FN=2
  - search: `postprocess`, `MIN_COMPONENT_VOXELS`
  - next: Sweep per-class minimum component size on val.
- **S03:WT** (med) — WT errors are mostly false-positive lesions
  - evidence: WT FP=26 FN=2
  - search: `postprocess`, `MIN_COMPONENT_VOXELS`
  - next: Sweep per-class minimum component size on val.
- **S04:CC** (med) — CC predicted in cases where it is absent
  - evidence: 7 cases with empty GT but predicted CC
  - search: `postprocess`, `remove_small`
  - next: Add presence filtering for this class (size or confidence threshold).
- **S04:ED** (med) — ED predicted in cases where it is absent
  - evidence: 5 cases with empty GT but predicted ED
  - search: `postprocess`, `remove_small`
  - next: Add presence filtering for this class (size or confidence threshold).
- **S04:ET** (med) — ET predicted in cases where it is absent
  - evidence: 8 cases with empty GT but predicted ET
  - search: `postprocess`, `remove_small`
  - next: Add presence filtering for this class (size or confidence threshold).
- **S09** (med) — WT boundaries are poor relative to overlap
  - evidence: WT dice 0.638 vs NSD 0.471
  - search: `_wt_loss`, `postprocess`
  - next: Inspect boundary errors in worst5 cases; consider boundary-aware loss.

### INFRA

- **L01** (high) — Run died without a recorded failure
  - evidence: status says running, last update 121.4 h ago (epoch 11/15)
  - search: `_write_status`
  - next: Add a heartbeat/updated_at check; treat stale 'running' as crashed.

Rule catalogue and thresholds: docs/EVAL-PLAYBOOK.md
