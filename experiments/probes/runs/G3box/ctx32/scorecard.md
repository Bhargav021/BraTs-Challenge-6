# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `?` (epoch ?) · pred: `pred_post` · gate: ? · tta: ? · scored 39 · failed 0

**Checkpoint score 0.441** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.529 · F1 (2026) 0.402 · global Dice 0.545 · global NSD 0.250
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.365 | 0.478 | 0.479 | 0.314 | 130.891 | 33/39 | 0.720 | 24 | 22 (5) | 113 (68) | 24/3/6/6 |
| NET | 0.542 | 0.707 | 0.777 | 0.319 | 9.996 | 39/39 | 0.792 | 42 | 48 (5) | 137 (120) | 39/0/0/0 |
| CC | 0.179 | 0.233 | 0.138 | 0.120 | 246.914 | 23/39 | 0.427 | 8 | 33 (3) | 115 (103) | 12/6/5/16 |
| ED | 0.194 | 0.326 | 0.154 | 0.114 | 228.777 | 17/39 | 0.394 | 7 | 13 (0) | 37 (29) | 8/5/4/22 |
| TC | 0.549 | 0.706 | 0.854 | 0.309 | 9.873 | 39/39 | 0.865 | 41 | 50 (9) | 98 (89) | 39/0/0/0 |
| WT | 0.584 | 0.724 | 0.870 | 0.326 | 9.106 | 39/39 | 0.883 | 41 | 51 (8) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 22 (specks 5, small 4, islands 13; in tumour 9, touching own GT 3; under BG 13, NET 6, ET 3) · missed 113 (specks 68, small 23, lesions 22; predicted as NET 80, BG 27, ET 5, ED 1) · fragmented lesions 2 (+3 pieces)
- **NET**: FP 48 (specks 5, small 10, islands 33; in tumour 1, touching own GT 0; under BG 47, CC 1) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 57, NET 46, ET 26, CC 5, ED 3) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 33 (specks 3, small 1, islands 29; in tumour 23, touching own GT 10; under NET 11, CC 10, BG 10, ET 2) · missed 115 (specks 103, small 5, lesions 7; predicted as NET 69, ET 20, ED 13, BG 13) · fragmented lesions 2 (+10 pieces)
- **ED**: FP 13 (specks 0, small 1, islands 12; in tumour 9, touching own GT 0; under NET 9, BG 4) · missed 37 (specks 29, small 4, lesions 4; predicted as BG 13, NET 12, ET 11, ED 1) · fragmented lesions 0 (+0 pieces)
- **TC**: FP 50 (specks 9, small 10, islands 31; in tumour 0, touching own GT 0; under BG 50) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 60, NET 31, ED 7) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 51 (specks 8, small 11, islands 32; in tumour 0, touching own GT 0; under BG 51) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 1, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00038-000, BraTS-PED-00051-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00078-000
- TC: BraTS-PED-00038-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00117-000
- WT: BraTS-PED-00038-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00117-000, BraTS-PED-00189-000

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
