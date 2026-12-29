# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep100.pt` (epoch 100) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.480** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.595 · F1 (2026) 0.468 · global Dice 0.559 · global NSD 0.287
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.396 | 0.523 | 0.494 | 0.311 | 132.760 | 32/39 | 0.745 | 24 | 13 (0) | 113 (68) | 23/2/7/7 |
| NET | 0.640 | 0.794 | 0.816 | 0.406 | 6.218 | 39/39 | 0.818 | 43 | 47 (40) | 136 (119) | 39/0/0/0 |
| CC | 0.133 | 0.145 | 0.096 | 0.080 | 279.368 | 27/39 | 0.372 | 7 | 41 (0) | 116 (103) | 15/10/2/12 |
| ED | 0.108 | 0.236 | 0.147 | 0.080 | 256.397 | 18/39 | 0.449 | 6 | 26 (0) | 38 (30) | 7/6/5/21 |
| TC | 0.753 | 0.925 | 0.892 | 0.415 | 5.350 | 39/39 | 0.890 | 41 | 3 (3) | 98 (89) | 39/0/0/0 |
| WT | 0.778 | 0.945 | 0.911 | 0.431 | 4.237 | 39/39 | 0.911 | 41 | 3 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 13 (specks 0, small 0, islands 13; in tumour 12, touching own GT 3; under NET 9, ET 3, BG 1) · missed 113 (specks 68, small 24, lesions 21; predicted as NET 78, BG 32, ED 1, ET 1, CC 1) · fragmented lesions 2 (+4 pieces)
- **NET**: FP 47 (specks 40, small 5, islands 2; in tumour 40, touching own GT 9; under ET 17, CC 11, NET 8, BG 7, ED 4) · missed 136 (specks 119, small 13, lesions 4; predicted as BG 75, NET 30, ET 19, CC 7, ED 5) · fragmented lesions 5 (+9 pieces)
- **CC**: FP 41 (specks 0, small 0, islands 41; in tumour 39, touching own GT 9; under NET 25, CC 9, ET 5, BG 2) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 57, ED 25, ET 19, BG 15) · fragmented lesions 2 (+9 pieces)
- **ED**: FP 26 (specks 0, small 0, islands 26; in tumour 25, touching own GT 4; under NET 17, ED 4, ET 3, CC 1, BG 1) · missed 38 (specks 30, small 4, lesions 4; predicted as BG 17, ET 11, NET 10) · fragmented lesions 2 (+4 pieces)
- **TC**: FP 3 (specks 3, small 0, islands 0; in tumour 3, touching own GT 1; under ED 2, NET 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 75, NET 14, ED 9) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 3 (specks 0, small 0, islands 3; in tumour 2, touching own GT 2; under NET 2, BG 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 2) · fragmented lesions 2 (+2 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00185-000
- CC: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00019-000, BraTS-PED-00140-000, BraTS-PED-00008-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00014-000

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
