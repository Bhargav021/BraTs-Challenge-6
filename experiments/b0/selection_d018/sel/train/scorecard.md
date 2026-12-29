# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 220 · failed 0

**Checkpoint score 0.574** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.674 · F1 (2026) 0.510 · global Dice 0.685 · global NSD 0.364
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.481 | 0.631 | 0.628 | 0.404 | 82.049 | 180/220 | 0.791 | 188 | 66 (0) | 611 (422) | 148/20/12/40 |
| NET | 0.625 | 0.758 | 0.876 | 0.454 | 4.886 | 220/220 | 0.843 | 281 | 381 (320) | 1167 (1000) | 220/0/0/0 |
| CC | 0.288 | 0.444 | 0.440 | 0.268 | 150.425 | 109/220 | 0.710 | 96 | 81 (0) | 703 (519) | 74/19/16/111 |
| ED | 0.144 | 0.364 | 0.313 | 0.138 | 218.119 | 103/220 | 0.682 | 68 | 70 (0) | 523 (438) | 50/25/28/117 |
| TC | 0.744 | 0.915 | 0.924 | 0.457 | 3.326 | 220/220 | 0.926 | 222 | 18 (6) | 437 (378) | 220/0/0/0 |
| WT | 0.777 | 0.930 | 0.931 | 0.462 | 3.161 | 220/220 | 0.930 | 224 | 16 (0) | 239 (193) | 220/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 66 (specks 0, small 1, islands 65; in tumour 59, touching own GT 22; under NET 35, ET 17, ED 7, BG 7) · missed 611 (specks 422, small 122, lesions 67; predicted as NET 371, BG 165, ET 37, ED 23, CC 15) · fragmented lesions 18 (+22 pieces)
- **NET**: FP 381 (specks 320, small 31, islands 30; in tumour 342, touching own GT 102; under ET 132, CC 91, NET 84, BG 40, ED 34) · missed 1167 (specks 1000, small 132, lesions 35; predicted as ET 339, BG 329, ED 199, CC 162, NET 138) · fragmented lesions 52 (+110 pieces)
- **CC**: FP 81 (specks 0, small 1, islands 80; in tumour 73, touching own GT 31; under NET 35, CC 30, BG 8, ET 8) · missed 703 (specks 519, small 133, lesions 51; predicted as NET 323, ET 263, BG 70, ED 29, CC 18) · fragmented lesions 16 (+37 pieces)
- **ED**: FP 70 (specks 0, small 2, islands 68; in tumour 45, touching own GT 11; under NET 37, BG 26, ED 6, ET 1) · missed 523 (specks 438, small 43, lesions 42; predicted as NET 231, BG 185, ET 56, CC 31, ED 20) · fragmented lesions 9 (+14 pieces)
- **TC**: FP 18 (specks 6, small 0, islands 12; in tumour 7, touching own GT 7; under BG 11, NET 4, ED 1, CC 1, ET 1) · missed 437 (specks 378, small 37, lesions 22; predicted as BG 299, ED 114, NET 24) · fragmented lesions 6 (+7 pieces)
- **WT**: FP 16 (specks 0, small 0, islands 16; in tumour 5, touching own GT 5; under BG 12, ED 2, NET 1, ET 1) · missed 239 (specks 193, small 24, lesions 22; predicted as BG 222, ED 10, NET 7) · fragmented lesions 5 (+5 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00006-000, BraTS-PED-00015-000, BraTS-PED-00016-000, BraTS-PED-00022-000, BraTS-PED-00025-000
- NET: BraTS-PED-00141-000, BraTS-PED-00003-000, BraTS-PED-00097-000, BraTS-PED-00147-000, BraTS-PED-00005-000
- CC: BraTS-PED-00003-000, BraTS-PED-00004-000, BraTS-PED-00015-000, BraTS-PED-00021-000, BraTS-PED-00030-000
- ED: BraTS-PED-00002-000, BraTS-PED-00010-000, BraTS-PED-00016-000, BraTS-PED-00022-000, BraTS-PED-00025-000
- TC: BraTS-PED-00092-000, BraTS-PED-00147-000, BraTS-PED-00123-000, BraTS-PED-00145-000, BraTS-PED-00164-000
- WT: BraTS-PED-00147-000, BraTS-PED-00123-000, BraTS-PED-00164-000, BraTS-PED-00152-000, BraTS-PED-00157-000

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
