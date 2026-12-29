# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: True · scored 39 · failed 0

**Checkpoint score 0.522** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.677 · F1 (2026) 0.487 · global Dice 0.585 · global NSD 0.305
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.400 | 0.589 | 0.507 | 0.326 | 136.329 | 31/39 | 0.782 | 23 | 6 (0) | 114 (69) | 21/1/9/8 |
| NET | 0.679 | 0.893 | 0.839 | 0.424 | 5.482 | 39/39 | 0.836 | 42 | 3 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.109 | 0.180 | 0.124 | 0.083 | 282.294 | 24/39 | 0.496 | 6 | 28 (0) | 117 (104) | 11/7/6/15 |
| ED | 0.191 | 0.490 | 0.210 | 0.123 | 209.990 | 15/39 | 0.469 | 7 | 8 (0) | 37 (30) | 7/3/5/24 |
| TC | 0.755 | 0.944 | 0.908 | 0.431 | 4.477 | 39/39 | 0.907 | 41 | 0 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.790 | 0.966 | 0.921 | 0.446 | 3.894 | 39/39 | 0.922 | 41 | 0 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 6 (specks 0, small 0, islands 6; in tumour 6, touching own GT 3; under ET 3, NET 3) · missed 114 (specks 69, small 24, lesions 21; predicted as NET 81, BG 29, ET 2, ED 1, CC 1) · fragmented lesions 2 (+3 pieces)
- **NET**: FP 3 (specks 0, small 0, islands 3; in tumour 3, touching own GT 0; under CC 2, ED 1) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 70, NET 33, ET 23, ED 6, CC 5) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 28 (specks 0, small 1, islands 27; in tumour 28, touching own GT 9; under NET 15, CC 9, ET 4) · missed 117 (specks 104, small 5, lesions 8; predicted as NET 68, ET 20, BG 15, ED 14) · fragmented lesions 2 (+9 pieces)
- **ED**: FP 8 (specks 0, small 0, islands 8; in tumour 8, touching own GT 1; under NET 8) · missed 37 (specks 30, small 4, lesions 3; predicted as BG 15, ET 12, NET 9, ED 1) · fragmented lesions 1 (+1 pieces)
- **TC**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 73, NET 15, ED 10) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 1, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00185-000, BraTS-PED-00140-000, BraTS-PED-00144-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00133-000, BraTS-PED-00008-000, BraTS-PED-00019-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00117-000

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
