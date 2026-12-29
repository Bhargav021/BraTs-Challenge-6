# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep065.pt` (epoch 65) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.477** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.598 · F1 (2026) 0.461 · global Dice 0.562 · global NSD 0.273
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.359 | 0.482 | 0.452 | 0.282 | 147.310 | 34/39 | 0.730 | 24 | 19 (0) | 113 (68) | 24/4/6/5 |
| NET | 0.626 | 0.786 | 0.822 | 0.382 | 6.070 | 39/39 | 0.827 | 41 | 65 (54) | 138 (120) | 39/0/0/0 |
| CC | 0.144 | 0.192 | 0.151 | 0.113 | 268.981 | 28/39 | 0.513 | 10 | 46 (0) | 113 (102) | 14/11/3/11 |
| ED | 0.113 | 0.256 | 0.133 | 0.067 | 263.483 | 16/39 | 0.385 | 7 | 17 (0) | 37 (30) | 7/4/5/23 |
| TC | 0.740 | 0.913 | 0.896 | 0.387 | 5.167 | 39/39 | 0.903 | 40 | 5 (2) | 99 (89) | 39/0/0/0 |
| WT | 0.781 | 0.957 | 0.916 | 0.406 | 3.754 | 39/39 | 0.918 | 41 | 1 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 19 (specks 0, small 0, islands 19; in tumour 19, touching own GT 3; under NET 16, ET 3) · missed 113 (specks 68, small 24, lesions 21; predicted as NET 82, BG 28, ET 2, ED 1) · fragmented lesions 3 (+3 pieces)
- **NET**: FP 65 (specks 54, small 6, islands 5; in tumour 59, touching own GT 8; under CC 21, ED 18, ET 13, NET 7, BG 6) · missed 138 (specks 120, small 13, lesions 5; predicted as BG 57, NET 48, ET 23, CC 9, ED 1) · fragmented lesions 3 (+8 pieces)
- **CC**: FP 46 (specks 0, small 0, islands 46; in tumour 44, touching own GT 7; under NET 32, CC 6, ET 6, BG 2) · missed 113 (specks 102, small 4, lesions 7; predicted as NET 63, ET 26, BG 15, ED 9) · fragmented lesions 2 (+7 pieces)
- **ED**: FP 17 (specks 0, small 0, islands 17; in tumour 15, touching own GT 5; under NET 12, ED 3, BG 2) · missed 37 (specks 30, small 4, lesions 3; predicted as BG 15, NET 12, ET 8, CC 2) · fragmented lesions 3 (+5 pieces)
- **TC**: FP 5 (specks 2, small 0, islands 3; in tumour 3, touching own GT 1; under ED 3, BG 2) · missed 99 (specks 89, small 4, lesions 6; predicted as BG 66, NET 28, ED 5) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 1 (specks 0, small 0, islands 1; in tumour 0, touching own GT 1; under BG 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 2) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00035-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00019-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00133-000
- WT: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00008-000, BraTS-PED-00140-000, BraTS-PED-00117-000

## Conventions

- source: BraTS 2026 PED evaluator BraTS_evaluation 0.0.8 configs/config_ped.yaml (Panoptica)
- regions: config_ped.yaml label groups: et [1], netc [2], cc [3], ed [4], tc [1,2,3], wt [1,2,3,4]
- instances: plain 26-connected components of GT and prediction; no grouping, no size cutoff
- matching: one-to-one, maximum total Dice over overlapping pairs (Dice > 1e-6), linear_sum_assignment
- f1: TP / (TP + FP/2 + FN/2)
- f1_ckpt: F1 with GT instances <= 10 voxels as ignore regions (D-018): a missed GT speck is no FN, a found one and its matched prediction are neither TP nor FP; every unmatched prediction is an FP
- global: whole-region Dice/NSD/HD95; NSD at 0.5 voxel and HD95 in voxels (Panoptica passes no spacing); one side empty or no overlap: 0 / 0 / 373
- both_empty: not scored (Panoptica NaN): skipped by every mean; counted as presence TN
- matched_instances: inst_* = mean Dice/NSD(1 mm)/HD95(pooled) over matched pairs; None when nothing matched
- speck: instance <= 10 voxels, counted separately (n_fp_speck, n_fn_speck)
- checkpoint_score: mean over regions of mean(f1_ckpt, global_dice, global_nsd); our weighting, HD95 not scored
