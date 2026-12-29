# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F3/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.495** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.609 · F1 (2026) 0.469 · global Dice 0.598 · global NSD 0.278
**Rare score 0.299** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.471 | 0.614 | 0.600 | 0.342 | 79.085 | 40/52 | 0.746 | 37 | 18 (0) | 130 (85) | 33/4/3/12 |
| NET | 0.610 | 0.794 | 0.794 | 0.360 | 12.439 | 52/52 | 0.812 | 52 | 9 (0) | 318 (256) | 51/0/1/0 |
| CC | 0.164 | 0.250 | 0.244 | 0.153 | 209.015 | 33/52 | 0.525 | 18 | 51 (0) | 145 (101) | 17/10/6/19 |
| ED | 0.068 | 0.210 | 0.204 | 0.074 | 249.032 | 20/52 | 0.621 | 10 | 17 (0) | 154 (126) | 7/6/7/32 |
| TC | 0.740 | 0.882 | 0.864 | 0.359 | 13.129 | 52/52 | 0.883 | 52 | 6 (0) | 89 (74) | 51/0/1/0 |
| WT | 0.760 | 0.902 | 0.881 | 0.377 | 12.090 | 52/52 | 0.896 | 53 | 7 (0) | 53 (43) | 51/0/1/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 18 (specks 0, small 0, islands 18; in tumour 14, touching own GT 7; under NET 9, ET 5, BG 4) · missed 130 (specks 85, small 28, lesions 17; predicted as NET 76, BG 33, ET 16, CC 5) · fragmented lesions 4 (+8 pieces)
- **NET**: FP 9 (specks 0, small 0, islands 9; in tumour 4, touching own GT 4; under BG 5, NET 4) · missed 318 (specks 256, small 39, lesions 23; predicted as ET 110, BG 86, NET 70, CC 35, ED 17) · fragmented lesions 3 (+4 pieces)
- **CC**: FP 51 (specks 0, small 1, islands 50; in tumour 47, touching own GT 9; under NET 34, CC 8, ET 4, BG 4, ED 1) · missed 145 (specks 101, small 27, lesions 17; predicted as ET 68, NET 54, BG 14, CC 9) · fragmented lesions 3 (+9 pieces)
- **ED**: FP 17 (specks 0, small 0, islands 17; in tumour 16, touching own GT 4; under NET 13, ED 3, BG 1) · missed 154 (specks 126, small 16, lesions 12; predicted as NET 65, BG 37, ET 28, CC 18, ED 6) · fragmented lesions 4 (+5 pieces)
- **TC**: FP 6 (specks 0, small 0, islands 6; in tumour 1, touching own GT 1; under BG 5, NET 1) · missed 89 (specks 74, small 6, lesions 9; predicted as BG 52, NET 23, ED 14) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 7 (specks 0, small 0, islands 7; in tumour 2, touching own GT 2; under BG 5, NET 1, ED 1) · missed 53 (specks 43, small 4, lesions 6; predicted as BG 46, NET 6, ED 1) · fragmented lesions 2 (+2 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00058-000, BraTS-PED-00065-000, BraTS-PED-00137-000, BraTS-PED-00144-000
- NET: BraTS-PED-00152-000, BraTS-PED-00155-000, BraTS-PED-00095-000, BraTS-PED-00028-000, BraTS-PED-00170-000
- CC: BraTS-PED-00013-000, BraTS-PED-00058-000, BraTS-PED-00085-000, BraTS-PED-00087-000, BraTS-PED-00095-000
- ED: BraTS-PED-00036-000, BraTS-PED-00065-000, BraTS-PED-00085-000, BraTS-PED-00130-000, BraTS-PED-00139-000
- TC: BraTS-PED-00152-000, BraTS-PED-00095-000, BraTS-PED-00155-000, BraTS-PED-00144-000, BraTS-PED-00153-000
- WT: BraTS-PED-00152-000, BraTS-PED-00095-000, BraTS-PED-00155-000, BraTS-PED-00153-000, BraTS-PED-00151-000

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
