# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep075.pt` (epoch 75) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.474** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.587 · F1 (2026) 0.466 · global Dice 0.560 · global NSD 0.276
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.376 | 0.507 | 0.469 | 0.301 | 140.629 | 33/39 | 0.733 | 25 | 19 (0) | 112 (68) | 22/3/8/6 |
| NET | 0.613 | 0.776 | 0.824 | 0.381 | 5.269 | 39/39 | 0.821 | 42 | 68 (60) | 137 (120) | 39/0/0/0 |
| CC | 0.119 | 0.140 | 0.118 | 0.085 | 278.978 | 27/39 | 0.463 | 7 | 44 (0) | 116 (103) | 14/10/3/12 |
| ED | 0.160 | 0.215 | 0.133 | 0.091 | 243.488 | 22/39 | 0.356 | 9 | 28 (0) | 35 (29) | 10/10/2/17 |
| TC | 0.746 | 0.926 | 0.898 | 0.387 | 4.320 | 39/39 | 0.896 | 41 | 2 (1) | 98 (89) | 39/0/0/0 |
| WT | 0.781 | 0.957 | 0.919 | 0.411 | 3.187 | 39/39 | 0.920 | 41 | 1 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 19 (specks 0, small 0, islands 19; in tumour 18, touching own GT 5; under NET 13, ET 5, BG 1) · missed 112 (specks 68, small 24, lesions 20; predicted as NET 78, BG 30, ED 2, ET 1, CC 1) · fragmented lesions 3 (+5 pieces)
- **NET**: FP 68 (specks 60, small 7, islands 1; in tumour 63, touching own GT 4; under CC 38, ET 18, BG 5, NET 4, ED 3) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 54, NET 38, ET 22, ED 17, CC 6) · fragmented lesions 2 (+4 pieces)
- **CC**: FP 44 (specks 0, small 2, islands 42; in tumour 39, touching own GT 11; under NET 29, CC 8, BG 5, ED 1, ET 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 66, ET 23, BG 14, ED 13) · fragmented lesions 3 (+11 pieces)
- **ED**: FP 28 (specks 0, small 0, islands 28; in tumour 26, touching own GT 4; under NET 22, ED 4, BG 2) · missed 35 (specks 29, small 4, lesions 2; predicted as BG 13, ET 12, NET 9, ED 1) · fragmented lesions 2 (+4 pieces)
- **TC**: FP 2 (specks 1, small 0, islands 1; in tumour 0, touching own GT 0; under BG 2) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 58, ED 21, NET 19) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 1 (specks 0, small 0, islands 1; in tumour 0, touching own GT 0; under BG 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 2) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00035-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00078-000
- TC: BraTS-PED-00144-000, BraTS-PED-00019-000, BraTS-PED-00185-000, BraTS-PED-00133-000, BraTS-PED-00008-000
- WT: BraTS-PED-00185-000, BraTS-PED-00099-000, BraTS-PED-00008-000, BraTS-PED-00117-000, BraTS-PED-00140-000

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
