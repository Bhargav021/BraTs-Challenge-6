# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep090.pt` (epoch 90) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.488** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.605 · F1 (2026) 0.474 · global Dice 0.568 · global NSD 0.292
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.412 | 0.538 | 0.480 | 0.323 | 108.761 | 33/39 | 0.657 | 27 | 16 (0) | 110 (68) | 25/3/5/6 |
| NET | 0.605 | 0.752 | 0.827 | 0.404 | 5.885 | 39/39 | 0.826 | 42 | 66 (53) | 137 (120) | 39/0/0/0 |
| CC | 0.134 | 0.151 | 0.120 | 0.088 | 278.765 | 27/39 | 0.443 | 7 | 38 (0) | 116 (103) | 14/10/3/12 |
| ED | 0.155 | 0.304 | 0.164 | 0.094 | 236.560 | 18/39 | 0.441 | 7 | 20 (0) | 37 (30) | 9/6/3/21 |
| TC | 0.750 | 0.926 | 0.900 | 0.412 | 4.605 | 39/39 | 0.899 | 41 | 4 (4) | 98 (89) | 39/0/0/0 |
| WT | 0.789 | 0.957 | 0.918 | 0.430 | 3.815 | 39/39 | 0.918 | 41 | 1 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 16 (specks 0, small 0, islands 16; in tumour 16, touching own GT 5; under NET 13, ET 3) · missed 110 (specks 68, small 23, lesions 19; predicted as NET 76, BG 28, ET 4, ED 1, CC 1) · fragmented lesions 4 (+5 pieces)
- **NET**: FP 66 (specks 53, small 7, islands 6; in tumour 60, touching own GT 15; under CC 23, ET 19, NET 10, ED 8, BG 6) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 61, NET 41, ET 21, CC 7, ED 7) · fragmented lesions 9 (+15 pieces)
- **CC**: FP 38 (specks 0, small 1, islands 37; in tumour 37, touching own GT 9; under NET 23, CC 9, ET 5, BG 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 69, ET 20, ED 14, BG 13) · fragmented lesions 2 (+9 pieces)
- **ED**: FP 20 (specks 0, small 0, islands 20; in tumour 19, touching own GT 4; under NET 17, ED 2, BG 1) · missed 37 (specks 30, small 4, lesions 3; predicted as BG 14, ET 13, NET 10) · fragmented lesions 2 (+4 pieces)
- **TC**: FP 4 (specks 4, small 0, islands 0; in tumour 3, touching own GT 3; under NET 3, BG 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 61, NET 25, ED 11, ET 1) · fragmented lesions 1 (+3 pieces)
- **WT**: FP 1 (specks 0, small 0, islands 1; in tumour 1, touching own GT 1; under NET 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 2) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00140-000
- CC: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- TC: BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00133-000, BraTS-PED-00008-000, BraTS-PED-00019-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00117-000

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
