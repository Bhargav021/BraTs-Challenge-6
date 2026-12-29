# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/tmp/pkg/results/b0/ep100.pt` (epoch 100) · pred: `pred_raw` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.434** = mean over regions of mean(F1, global Dice, global NSD) · F1 0.458 · global Dice 0.555 · global NSD 0.287
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN.

| Region | F1 | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.377 | 0.484 | 0.316 | 112.479 | 35/39 | 0.652 | 33 | 75 (36) | 104 (67) | 28/5/2/4 |
| NET | 0.640 | 0.816 | 0.405 | 6.190 | 39/39 | 0.818 | 43 | 47 (40) | 136 (119) | 39/0/0/0 |
| CC | 0.113 | 0.101 | 0.086 | 276.207 | 30/39 | 0.370 | 9 | 131 (58) | 114 (102) | 16/13/1/9 |
| ED | 0.088 | 0.127 | 0.070 | 272.344 | 21/39 | 0.423 | 7 | 57 (17) | 37 (30) | 8/9/4/18 |
| TC | 0.753 | 0.892 | 0.415 | 5.351 | 39/39 | 0.890 | 41 | 3 (3) | 98 (89) | 39/0/0/0 |
| WT | 0.778 | 0.911 | 0.431 | 4.237 | 39/39 | 0.911 | 41 | 3 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 75 (specks 36, small 26, islands 13; in tumour 73, touching own GT 16; under NET 56, ET 14, CC 2, BG 2, ED 1) · missed 104 (specks 67, small 23, lesions 14; predicted as NET 69, BG 32, ED 1, ET 1, CC 1) · fragmented lesions 8 (+17 pieces)
- **NET**: FP 47 (specks 40, small 5, islands 2; in tumour 40, touching own GT 9; under ET 17, CC 11, NET 8, BG 7, ED 4) · missed 136 (specks 119, small 13, lesions 4; predicted as BG 75, NET 29, ET 19, CC 7, ED 6) · fragmented lesions 5 (+9 pieces)
- **CC**: FP 131 (specks 58, small 32, islands 41; in tumour 126, touching own GT 57; under CC 57, NET 54, ET 15, BG 5) · missed 114 (specks 102, small 5, lesions 7; predicted as NET 57, ED 26, ET 16, BG 15) · fragmented lesions 4 (+57 pieces)
- **ED**: FP 57 (specks 17, small 14, islands 26; in tumour 55, touching own GT 7; under NET 28, CC 11, ET 8, ED 7, BG 3) · missed 37 (specks 30, small 4, lesions 3; predicted as BG 17, ET 11, NET 9) · fragmented lesions 3 (+7 pieces)
- **TC**: FP 3 (specks 3, small 0, islands 0; in tumour 3, touching own GT 1; under ED 2, NET 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 75, NET 13, ED 10) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 3 (specks 0, small 0, islands 3; in tumour 2, touching own GT 2; under NET 2, BG 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 2) · fragmented lesions 2 (+2 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00065-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00117-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00185-000
- CC: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- TC: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00019-000, BraTS-PED-00140-000, BraTS-PED-00008-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00014-000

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
