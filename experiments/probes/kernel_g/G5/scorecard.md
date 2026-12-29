# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/G5/snapshots/ep010.pt` (epoch 10) · pred: `pred_post` · gate: none · tta: False · scored 8 · failed 0

**Checkpoint score 0.760** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.747 · F1 (2026) 0.340 · global Dice 0.922 · global NSD 0.610
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.418 | 0.792 | 0.893 | 0.612 | 1.551 | 8/8 | 0.887 | 10 | 1 (0) | 53 (47) | 8/0/0/0 |
| NET | 0.191 | 0.515 | 0.875 | 0.589 | 1.819 | 8/8 | 0.858 | 10 | 1 (0) | 183 (149) | 8/0/0/0 |
| CC | 0.419 | 0.717 | 0.923 | 0.666 | 1.602 | 8/8 | 0.823 | 23 | 4 (0) | 137 (113) | 8/0/0/0 |
| ED | 0.180 | 0.623 | 0.905 | 0.616 | 4.199 | 8/8 | 0.913 | 11 | 1 (0) | 122 (103) | 8/0/0/0 |
| TC | 0.366 | 0.833 | 0.966 | 0.590 | 1.413 | 8/8 | 0.966 | 8 | 0 (0) | 40 (36) | 8/0/0/0 |
| WT | 0.463 | 1.000 | 0.968 | 0.590 | 1.350 | 8/8 | 0.968 | 8 | 0 (0) | 26 (26) | 8/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 1 (specks 0, small 0, islands 1; in tumour 1, touching own GT 1; under ET 1) · missed 53 (specks 47, small 3, lesions 3; predicted as NET 27, BG 14, CC 7, ED 3, ET 2) · fragmented lesions 1 (+1 pieces)
- **NET**: FP 1 (specks 0, small 0, islands 1; in tumour 1, touching own GT 1; under NET 1) · missed 183 (specks 149, small 27, lesions 7; predicted as ET 78, BG 50, ED 32, CC 22, NET 1) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 4 (specks 0, small 0, islands 4; in tumour 4, touching own GT 4; under CC 4) · missed 137 (specks 113, small 19, lesions 5; predicted as ET 93, NET 24, BG 13, ED 7) · fragmented lesions 4 (+5 pieces)
- **ED**: FP 1 (specks 0, small 0, islands 1; in tumour 1, touching own GT 1; under ED 1) · missed 122 (specks 103, small 8, lesions 11; predicted as BG 38, NET 37, ET 27, CC 19, ED 1) · fragmented lesions 1 (+1 pieces)
- **TC**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 40 (specks 36, small 3, lesions 1; predicted as BG 21, ED 19) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 26 (specks 26, small 0, lesions 0; predicted as BG 26) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00036-000, BraTS-PED-00017-000, BraTS-PED-00031-000, BraTS-PED-00091-000, BraTS-PED-00028-000
- NET: BraTS-PED-00091-000, BraTS-PED-00028-000, BraTS-PED-00034-000, BraTS-PED-00031-000, BraTS-PED-00032-000
- CC: BraTS-PED-00034-000, BraTS-PED-00017-000, BraTS-PED-00009-000, BraTS-PED-00091-000, BraTS-PED-00031-000
- ED: BraTS-PED-00036-000, BraTS-PED-00031-000, BraTS-PED-00032-000, BraTS-PED-00009-000, BraTS-PED-00017-000
- TC: BraTS-PED-00091-000, BraTS-PED-00036-000, BraTS-PED-00009-000, BraTS-PED-00028-000, BraTS-PED-00034-000
- WT: BraTS-PED-00028-000, BraTS-PED-00034-000, BraTS-PED-00017-000, BraTS-PED-00031-000, BraTS-PED-00036-000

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
