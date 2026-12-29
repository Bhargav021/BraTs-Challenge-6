# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep085.pt` (epoch 85) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.479** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.589 · F1 (2026) 0.455 · global Dice 0.556 · global NSD 0.291
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.392 | 0.564 | 0.476 | 0.315 | 129.627 | 33/39 | 0.713 | 26 | 15 (0) | 111 (69) | 23/3/7/6 |
| NET | 0.627 | 0.784 | 0.835 | 0.419 | 5.327 | 39/39 | 0.836 | 42 | 40 (31) | 137 (120) | 39/0/0/0 |
| CC | 0.136 | 0.161 | 0.112 | 0.093 | 275.614 | 26/39 | 0.430 | 7 | 30 (0) | 116 (103) | 11/9/6/13 |
| ED | 0.085 | 0.196 | 0.102 | 0.054 | 269.852 | 17/39 | 0.336 | 6 | 22 (0) | 38 (30) | 6/5/6/22 |
| TC | 0.731 | 0.904 | 0.897 | 0.424 | 4.482 | 39/39 | 0.896 | 41 | 7 (3) | 98 (89) | 39/0/0/0 |
| WT | 0.757 | 0.924 | 0.916 | 0.440 | 3.547 | 39/39 | 0.917 | 41 | 6 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 15 (specks 0, small 0, islands 15; in tumour 13, touching own GT 6; under NET 7, ET 6, BG 2) · missed 111 (specks 69, small 23, lesions 19; predicted as NET 81, BG 28, ET 1, ED 1) · fragmented lesions 4 (+6 pieces)
- **NET**: FP 40 (specks 31, small 2, islands 7; in tumour 35, touching own GT 9; under CC 13, NET 8, ED 7, ET 7, BG 5) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 64, NET 43, ET 21, CC 7, ED 2) · fragmented lesions 7 (+9 pieces)
- **CC**: FP 30 (specks 0, small 1, islands 29; in tumour 27, touching own GT 8; under NET 15, CC 8, ET 4, BG 3) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 67, ET 24, BG 15, ED 10) · fragmented lesions 3 (+8 pieces)
- **ED**: FP 22 (specks 0, small 0, islands 22; in tumour 19, touching own GT 11; under NET 10, ED 9, BG 3) · missed 38 (specks 30, small 4, lesions 4; predicted as NET 14, BG 13, ET 9, ED 2) · fragmented lesions 4 (+11 pieces)
- **TC**: FP 7 (specks 3, small 0, islands 4; in tumour 4, touching own GT 2; under BG 3, ED 2, NET 2) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 64, NET 27, ED 6, ET 1) · fragmented lesions 1 (+2 pieces)
- **WT**: FP 6 (specks 0, small 0, islands 6; in tumour 3, touching own GT 3; under NET 3, BG 3) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 2, ED 1) · fragmented lesions 2 (+3 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00133-000
- CC: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- TC: BraTS-PED-00019-000, BraTS-PED-00185-000, BraTS-PED-00133-000, BraTS-PED-00008-000, BraTS-PED-00140-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00117-000, BraTS-PED-00133-000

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
