# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `?` (epoch ?) · pred: `pred_raw` · gate: ? · tta: ? · scored 220 · failed 0

**Checkpoint score 0.492** = mean over regions of mean(F1, global Dice, global NSD) · F1 0.483 · global Dice 0.651 · global NSD 0.341
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN.

| Region | F1 | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.448 | 0.594 | 0.382 | 95.215 | 194/220 | 0.734 | 243 | 444 (275) | 556 (409) | 157/34/3/26 |
| NET | 0.623 | 0.872 | 0.446 | 5.548 | 220/220 | 0.850 | 272 | 394 (311) | 1176 (1005) | 220/0/0/0 |
| CC | 0.247 | 0.337 | 0.209 | 187.913 | 149/220 | 0.616 | 206 | 600 (310) | 593 (477) | 87/59/3/71 |
| ED | 0.102 | 0.253 | 0.106 | 245.660 | 125/220 | 0.683 | 65 | 183 (67) | 526 (438) | 62/47/16/95 |
| TC | 0.727 | 0.922 | 0.447 | 4.239 | 220/220 | 0.924 | 222 | 64 (35) | 437 (378) | 220/0/0/0 |
| WT | 0.753 | 0.930 | 0.454 | 3.793 | 220/220 | 0.930 | 224 | 52 (25) | 239 (193) | 220/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 444 (specks 275, small 101, islands 68; in tumour 392, touching own GT 78; under NET 260, ET 65, BG 53, ED 36, CC 30) · missed 556 (specks 409, small 102, lesions 45; predicted as NET 306, BG 162, ET 53, ED 24, CC 11) · fragmented lesions 50 (+83 pieces)
- **NET**: FP 394 (specks 311, small 41, islands 42; in tumour 325, touching own GT 115; under ET 130, NET 84, BG 69, CC 62, ED 49) · missed 1176 (specks 1005, small 131, lesions 40; predicted as ET 365, BG 300, ED 210, CC 186, NET 115) · fragmented lesions 43 (+121 pieces)
- **CC**: FP 600 (specks 310, small 184, islands 106; in tumour 533, touching own GT 81; under NET 283, ET 177, CC 67, BG 67, ED 6) · missed 593 (specks 477, small 89, lesions 27; predicted as NET 252, ET 222, BG 52, CC 40, ED 27) · fragmented lesions 29 (+90 pieces)
- **ED**: FP 183 (specks 67, small 48, islands 68; in tumour 125, touching own GT 23; under NET 98, BG 58, ED 14, ET 12, CC 1) · missed 526 (specks 438, small 44, lesions 44; predicted as NET 234, BG 170, ET 62, CC 39, ED 21) · fragmented lesions 15 (+26 pieces)
- **TC**: FP 64 (specks 35, small 14, islands 15; in tumour 24, touching own GT 13; under BG 40, ED 14, NET 4, ET 4, CC 2) · missed 437 (specks 378, small 37, lesions 22; predicted as BG 279, ED 134, NET 22, ET 1, CC 1) · fragmented lesions 9 (+13 pieces)
- **WT**: FP 52 (specks 25, small 11, islands 16; in tumour 8, touching own GT 12; under BG 44, ED 3, ET 3, NET 2) · missed 239 (specks 193, small 24, lesions 22; predicted as BG 228, NET 5, ED 5, ET 1) · fragmented lesions 10 (+12 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00006-000, BraTS-PED-00015-000, BraTS-PED-00016-000, BraTS-PED-00022-000, BraTS-PED-00025-000
- NET: BraTS-PED-00141-000, BraTS-PED-00147-000, BraTS-PED-00003-000, BraTS-PED-00097-000, BraTS-PED-00091-000
- CC: BraTS-PED-00003-000, BraTS-PED-00004-000, BraTS-PED-00015-000, BraTS-PED-00021-000, BraTS-PED-00025-000
- ED: BraTS-PED-00002-000, BraTS-PED-00010-000, BraTS-PED-00016-000, BraTS-PED-00022-000, BraTS-PED-00025-000
- TC: BraTS-PED-00147-000, BraTS-PED-00092-000, BraTS-PED-00123-000, BraTS-PED-00135-000, BraTS-PED-00157-000
- WT: BraTS-PED-00147-000, BraTS-PED-00123-000, BraTS-PED-00157-000, BraTS-PED-00164-000, BraTS-PED-00152-000

## Conventions

- source: BraTS 2026 PED evaluator BraTS_evaluation 0.0.8 configs/config_ped.yaml (Panoptica)
- regions: config_ped.yaml label groups: et [1], netc [2], cc [3], ed [4], tc [1,2,3], wt [1,2,3,4]
- instances: plain 26-connected components of GT and prediction; no grouping, no size cutoff
- matching: one-to-one, maximum total Dice over overlapping pairs (Dice > 1e-6), linear_sum_assignment
- f1: TP / (TP + FP/2 + FN/2)
- global: whole-region Dice/NSD/HD95; NSD at 0.5 voxel and HD95 in voxels (Panoptica passes no spacing); one side empty or no overlap: 0 / 0 / 373
- both_empty: not scored (Panoptica NaN): skipped by every mean; counted as presence TN
- matched_instances: inst_* = mean Dice/NSD(1 mm)/HD95(pooled) over matched pairs; None when nothing matched
- speck: instance <= 10 voxels, counted separately (n_fp_speck, n_fn_speck)
- checkpoint_score: mean over regions of mean(f1, global_dice, global_nsd); our weighting, HD95 not scored
