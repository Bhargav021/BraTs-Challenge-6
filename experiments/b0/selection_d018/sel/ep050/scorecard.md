# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep050.pt` (epoch 50) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.450** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.562 · F1 (2026) 0.455 · global Dice 0.538 · global NSD 0.248
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.392 | 0.471 | 0.433 | 0.286 | 127.774 | 37/39 | 0.669 | 29 | 35 (0) | 108 (68) | 28/7/2/2 |
| NET | 0.613 | 0.774 | 0.793 | 0.345 | 6.715 | 39/39 | 0.796 | 43 | 134 (114) | 136 (119) | 39/0/0/0 |
| CC | 0.148 | 0.160 | 0.107 | 0.090 | 274.433 | 33/39 | 0.408 | 11 | 56 (0) | 112 (101) | 16/16/1/6 |
| ED | 0.082 | 0.149 | 0.098 | 0.041 | 292.040 | 22/39 | 0.422 | 7 | 31 (0) | 37 (29) | 8/10/4/17 |
| TC | 0.726 | 0.885 | 0.890 | 0.353 | 5.389 | 39/39 | 0.893 | 40 | 10 (4) | 99 (89) | 39/0/0/0 |
| WT | 0.767 | 0.936 | 0.909 | 0.373 | 4.063 | 39/39 | 0.907 | 41 | 4 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 35 (specks 0, small 0, islands 35; in tumour 33, touching own GT 1; under NET 31, BG 2, ET 1, ED 1) · missed 108 (specks 68, small 23, lesions 17; predicted as NET 61, BG 27, CC 12, ET 7, ED 1) · fragmented lesions 3 (+3 pieces)
- **NET**: FP 134 (specks 114, small 12, islands 8; in tumour 106, touching own GT 13; under CC 61, BG 28, ET 23, NET 12, ED 10) · missed 136 (specks 119, small 12, lesions 5; predicted as NET 51, BG 45, ET 31, CC 9) · fragmented lesions 6 (+13 pieces)
- **CC**: FP 56 (specks 0, small 0, islands 56; in tumour 53, touching own GT 6; under NET 42, CC 6, ET 5, BG 3) · missed 112 (specks 101, small 4, lesions 7; predicted as NET 59, ET 31, BG 13, ED 9) · fragmented lesions 1 (+6 pieces)
- **ED**: FP 31 (specks 0, small 0, islands 31; in tumour 31, touching own GT 3; under NET 29, ED 2) · missed 37 (specks 29, small 4, lesions 4; predicted as BG 16, ET 11, NET 10) · fragmented lesions 1 (+3 pieces)
- **TC**: FP 10 (specks 4, small 2, islands 4; in tumour 8, touching own GT 4; under ED 4, NET 4, BG 2) · missed 99 (specks 89, small 4, lesions 6; predicted as BG 59, NET 35, ED 4, ET 1) · fragmented lesions 2 (+4 pieces)
- **WT**: FP 4 (specks 0, small 0, islands 4; in tumour 3, touching own GT 3; under NET 3, BG 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 3) · fragmented lesions 2 (+3 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00089-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00050-000, BraTS-PED-00065-000
- TC: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00019-000, BraTS-PED-00008-000, BraTS-PED-00133-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00117-000, BraTS-PED-00144-000, BraTS-PED-00099-000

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
