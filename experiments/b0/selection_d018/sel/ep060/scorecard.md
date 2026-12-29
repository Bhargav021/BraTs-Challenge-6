# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep060.pt` (epoch 60) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.458** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.570 · F1 (2026) 0.444 · global Dice 0.551 · global NSD 0.253
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.369 | 0.521 | 0.473 | 0.303 | 133.582 | 35/39 | 0.715 | 27 | 24 (0) | 110 (69) | 25/5/5/4 |
| NET | 0.624 | 0.778 | 0.810 | 0.352 | 6.250 | 39/39 | 0.814 | 41 | 69 (56) | 138 (120) | 39/0/0/0 |
| CC | 0.120 | 0.167 | 0.121 | 0.084 | 274.065 | 33/39 | 0.418 | 13 | 72 (0) | 110 (103) | 17/16/0/6 |
| ED | 0.064 | 0.114 | 0.097 | 0.042 | 299.502 | 24/39 | 0.425 | 7 | 35 (0) | 37 (29) | 7/12/5/15 |
| TC | 0.726 | 0.901 | 0.892 | 0.356 | 5.286 | 39/39 | 0.898 | 40 | 7 (3) | 99 (89) | 39/0/0/0 |
| WT | 0.760 | 0.936 | 0.914 | 0.380 | 3.710 | 39/39 | 0.914 | 41 | 4 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 24 (specks 0, small 1, islands 23; in tumour 21, touching own GT 2; under NET 19, BG 3, ET 2) · missed 110 (specks 69, small 24, lesions 17; predicted as NET 74, BG 26, ET 7, CC 2, ED 1) · fragmented lesions 2 (+2 pieces)
- **NET**: FP 69 (specks 56, small 7, islands 6; in tumour 59, touching own GT 12; under CC 24, ET 15, NET 12, BG 10, ED 8) · missed 138 (specks 120, small 13, lesions 5; predicted as BG 55, NET 43, ET 23, CC 9, ED 8) · fragmented lesions 6 (+12 pieces)
- **CC**: FP 72 (specks 0, small 1, islands 71; in tumour 64, touching own GT 5; under NET 53, BG 8, ET 5, CC 4, ED 2) · missed 110 (specks 103, small 2, lesions 5; predicted as NET 58, ET 32, BG 13, ED 7) · fragmented lesions 2 (+5 pieces)
- **ED**: FP 35 (specks 0, small 0, islands 35; in tumour 32, touching own GT 8; under NET 25, ED 7, BG 3) · missed 37 (specks 29, small 4, lesions 4; predicted as ET 13, NET 12, BG 11, CC 1) · fragmented lesions 2 (+8 pieces)
- **TC**: FP 7 (specks 3, small 1, islands 3; in tumour 4, touching own GT 2; under BG 3, ED 2, NET 2) · missed 99 (specks 89, small 4, lesions 6; predicted as BG 60, NET 26, ED 12, ET 1) · fragmented lesions 1 (+2 pieces)
- **WT**: FP 4 (specks 0, small 0, islands 4; in tumour 0, touching own GT 0; under BG 4) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 44, NET 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00065-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00117-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00035-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00023-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00050-000, BraTS-PED-00051-000
- TC: BraTS-PED-00144-000, BraTS-PED-00019-000, BraTS-PED-00127-000, BraTS-PED-00133-000, BraTS-PED-00185-000
- WT: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00117-000, BraTS-PED-00008-000, BraTS-PED-00140-000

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
