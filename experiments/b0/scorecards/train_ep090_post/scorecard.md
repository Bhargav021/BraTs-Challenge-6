# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `?` (epoch ?) · pred: `pred_post` · gate: ? · tta: ? · scored 220 · failed 0

**Checkpoint score 0.510** = mean over regions of mean(F1, global Dice, global NSD) · F1 0.505 · global Dice 0.674 · global NSD 0.350
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN.

| Region | F1 | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.476 | 0.618 | 0.391 | 86.736 | 183/220 | 0.781 | 196 | 68 (0) | 603 (422) | 148/23/12/37 |
| NET | 0.624 | 0.873 | 0.446 | 5.535 | 220/220 | 0.850 | 272 | 388 (306) | 1176 (1005) | 220/0/0/0 |
| CC | 0.275 | 0.396 | 0.235 | 167.731 | 122/220 | 0.676 | 108 | 107 (0) | 691 (515) | 78/32/12/98 |
| ED | 0.136 | 0.305 | 0.127 | 219.623 | 104/220 | 0.687 | 63 | 69 (0) | 528 (439) | 56/26/22/116 |
| TC | 0.741 | 0.922 | 0.447 | 4.249 | 220/220 | 0.924 | 222 | 22 (6) | 437 (378) | 220/0/0/0 |
| WT | 0.778 | 0.930 | 0.454 | 3.800 | 220/220 | 0.930 | 224 | 16 (0) | 239 (193) | 220/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 68 (specks 0, small 0, islands 68; in tumour 62, touching own GT 15; under NET 43, ET 13, BG 7, ED 5) · missed 603 (specks 422, small 119, lesions 62; predicted as NET 349, BG 164, ET 52, ED 25, CC 13) · fragmented lesions 15 (+17 pieces)
- **NET**: FP 388 (specks 306, small 40, islands 42; in tumour 325, touching own GT 115; under ET 130, NET 84, BG 63, CC 62, ED 49) · missed 1176 (specks 1005, small 131, lesions 40; predicted as ET 376, BG 298, ED 210, CC 177, NET 115) · fragmented lesions 43 (+121 pieces)
- **CC**: FP 107 (specks 0, small 1, islands 106; in tumour 92, touching own GT 22; under NET 61, CC 21, BG 15, ET 8, ED 2) · missed 691 (specks 515, small 132, lesions 44; predicted as ET 287, NET 280, BG 54, CC 42, ED 28) · fragmented lesions 14 (+27 pieces)
- **ED**: FP 69 (specks 0, small 1, islands 68; in tumour 50, touching own GT 11; under NET 46, BG 19, ED 4) · missed 528 (specks 439, small 45, lesions 44; predicted as NET 235, BG 171, ET 62, CC 39, ED 21) · fragmented lesions 11 (+14 pieces)
- **TC**: FP 22 (specks 6, small 1, islands 15; in tumour 7, touching own GT 6; under BG 15, NET 4, ED 2, CC 1) · missed 437 (specks 378, small 37, lesions 22; predicted as BG 279, ED 134, NET 22, ET 1, CC 1) · fragmented lesions 5 (+6 pieces)
- **WT**: FP 16 (specks 0, small 0, islands 16; in tumour 1, touching own GT 3; under BG 15, NET 1) · missed 239 (specks 193, small 24, lesions 22; predicted as BG 228, NET 5, ED 5, ET 1) · fragmented lesions 3 (+3 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00006-000, BraTS-PED-00015-000, BraTS-PED-00016-000, BraTS-PED-00022-000, BraTS-PED-00025-000
- NET: BraTS-PED-00141-000, BraTS-PED-00147-000, BraTS-PED-00003-000, BraTS-PED-00097-000, BraTS-PED-00091-000
- CC: BraTS-PED-00003-000, BraTS-PED-00004-000, BraTS-PED-00015-000, BraTS-PED-00021-000, BraTS-PED-00030-000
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
