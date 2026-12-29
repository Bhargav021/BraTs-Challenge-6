# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/tmp/pkg/results/b0/best_brats_v18.pt` (epoch 90) · pred: `pred_raw` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.430** = mean over regions of mean(F1, global Dice, global NSD) · F1 0.450 · global Dice 0.555 · global NSD 0.283
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN.

| Region | F1 | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.361 | 0.454 | 0.303 | 117.303 | 37/39 | 0.628 | 36 | 92 (53) | 101 (67) | 29/7/1/2 |
| NET | 0.605 | 0.827 | 0.403 | 5.856 | 39/39 | 0.826 | 42 | 67 (53) | 137 (120) | 39/0/0/0 |
| CC | 0.112 | 0.110 | 0.081 | 282.109 | 32/39 | 0.414 | 10 | 124 (58) | 113 (102) | 16/15/1/7 |
| ED | 0.094 | 0.123 | 0.069 | 270.091 | 24/39 | 0.441 | 7 | 48 (16) | 37 (30) | 10/12/2/15 |
| TC | 0.750 | 0.900 | 0.412 | 4.604 | 39/39 | 0.899 | 41 | 5 (4) | 98 (89) | 39/0/0/0 |
| WT | 0.780 | 0.918 | 0.430 | 3.812 | 39/39 | 0.918 | 41 | 2 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 92 (specks 53, small 23, islands 16; in tumour 90, touching own GT 20; under NET 70, ET 16, BG 2, ED 2, CC 2) · missed 101 (specks 67, small 22, lesions 12; predicted as NET 68, BG 28, ET 4, ED 1) · fragmented lesions 8 (+20 pieces)
- **NET**: FP 67 (specks 53, small 8, islands 6; in tumour 61, touching own GT 16; under CC 23, ET 19, NET 11, ED 8, BG 6) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 62, NET 40, ET 19, CC 9, ED 7) · fragmented lesions 9 (+16 pieces)
- **CC**: FP 124 (specks 58, small 29, islands 37; in tumour 112, touching own GT 30; under NET 60, CC 29, ET 18, BG 12, ED 5) · missed 113 (specks 102, small 4, lesions 7; predicted as NET 67, ET 19, ED 14, BG 13) · fragmented lesions 2 (+30 pieces)
- **ED**: FP 48 (specks 16, small 12, islands 20; in tumour 43, touching own GT 9; under NET 35, ED 6, BG 5, CC 1, ET 1) · missed 37 (specks 30, small 4, lesions 3; predicted as BG 14, ET 12, NET 11) · fragmented lesions 4 (+9 pieces)
- **TC**: FP 5 (specks 4, small 1, islands 0; in tumour 4, touching own GT 4; under NET 4, BG 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 62, NET 24, ED 11, ET 1) · fragmented lesions 2 (+4 pieces)
- **WT**: FP 2 (specks 0, small 1, islands 1; in tumour 2, touching own GT 2; under NET 2) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 2) · fragmented lesions 2 (+2 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00065-000, BraTS-PED-00116-000, BraTS-PED-00117-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00140-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00050-000, BraTS-PED-00065-000
- TC: BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00133-000, BraTS-PED-00008-000, BraTS-PED-00019-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00117-000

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
