# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.366** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.490 · F1 (2026) 0.383 · global Dice 0.449 · global NSD 0.160
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.332 | 0.470 | 0.435 | 0.267 | 149.432 | 32/39 | 0.729 | 22 | 17 (0) | 115 (69) | 23/2/7/7 |
| NET | 0.584 | 0.746 | 0.659 | 0.216 | 28.325 | 39/39 | 0.706 | 40 | 29 (0) | 139 (120) | 39/0/0/0 |
| CC | 0.088 | 0.124 | 0.115 | 0.086 | 289.484 | 28/39 | 0.529 | 9 | 56 (0) | 114 (102) | 13/11/4/11 |
| ED | 0.037 | 0.053 | 0.012 | 0.010 | 339.682 | 21/39 | 0.094 | 2 | 16 (0) | 42 (30) | 4/9/8/18 |
| TC | 0.617 | 0.770 | 0.729 | 0.188 | 29.042 | 39/39 | 0.787 | 40 | 27 (0) | 99 (89) | 39/0/0/0 |
| WT | 0.641 | 0.781 | 0.744 | 0.192 | 28.558 | 39/39 | 0.802 | 40 | 28 (0) | 46 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 17 (specks 0, small 0, islands 17; in tumour 5, touching own GT 0; under BG 12, NET 5) · missed 115 (specks 69, small 24, lesions 22; predicted as NET 66, BG 47, ED 1, ET 1) · fragmented lesions 0 (+0 pieces)
- **NET**: FP 29 (specks 0, small 0, islands 29; in tumour 4, touching own GT 1; under BG 25, CC 3, NET 1) · missed 139 (specks 120, small 14, lesions 5; predicted as BG 95, ET 19, NET 18, CC 7) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 56 (specks 0, small 0, islands 56; in tumour 28, touching own GT 5; under BG 29, NET 16, CC 4, ET 4, ED 3) · missed 114 (specks 102, small 4, lesions 8; predicted as NET 70, BG 24, ET 16, CC 4) · fragmented lesions 2 (+5 pieces)
- **ED**: FP 16 (specks 0, small 0, islands 16; in tumour 9, touching own GT 3; under BG 7, NET 6, ED 3) · missed 42 (specks 30, small 4, lesions 8; predicted as BG 23, ET 10, NET 6, CC 3) · fragmented lesions 1 (+3 pieces)
- **TC**: FP 27 (specks 0, small 0, islands 27; in tumour 1, touching own GT 1; under BG 26, NET 1) · missed 99 (specks 89, small 4, lesions 6; predicted as BG 87, NET 11, ED 1) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 28 (specks 0, small 0, islands 28; in tumour 1, touching own GT 1; under BG 27, NET 1) · missed 46 (specks 41, small 0, lesions 5; predicted as BG 46) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- NET: BraTS-PED-00014-000, BraTS-PED-00019-000, BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00127-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00023-000, BraTS-PED-00035-000
- TC: BraTS-PED-00014-000, BraTS-PED-00008-000, BraTS-PED-00127-000, BraTS-PED-00013-000, BraTS-PED-00019-000
- WT: BraTS-PED-00014-000, BraTS-PED-00008-000, BraTS-PED-00127-000, BraTS-PED-00013-000, BraTS-PED-00234-000

## Conventions

- source: BraTS 2026 PED evaluator BraTS_evaluation 0.0.8 configs/config_ped.yaml (Panoptica)
- regions: config_ped.yaml label groups: et [1], netc [2], cc [3], ed [4], tc [1,2,3], wt [1,2,3,4]
- instances: plain 26-connected components of GT and prediction; no grouping, no size cutoff
- matching: one-to-one, maximum total Dice over overlapping pairs (Dice > 1e-6), linear_sum_assignment
- f1: TP / (TP + FP/2 + FN/2)
- f1_ckpt: F1 with GT instances <= 10 voxels as ignore regions (D-018): a missed GT speck is no FN, a found one and its matched prediction are neither TP nor FP; every unmatched prediction is an FP. Matching is Panoptica's, unchanged (GT specks take part); the ignore is applied after it
- global: whole-region Dice/NSD/HD95; NSD at 0.5 voxel and HD95 in voxels (Panoptica passes no spacing); one side empty or no overlap: 0 / 0 / 373
- both_empty: not scored (Panoptica NaN): skipped by every mean; counted as presence TN
- matched_instances: inst_* = mean Dice/NSD(1 mm)/HD95(pooled) over matched pairs; None when nothing matched
- speck: instance <= 10 voxels, counted separately (n_fp_speck, n_fn_speck)
- checkpoint_score: mean over regions of mean(f1_ckpt, global_dice, global_nsd); our weighting, HD95 not scored
