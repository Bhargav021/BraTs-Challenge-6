# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.500** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.626 · F1 (2026) 0.485 · global Dice 0.577 · global NSD 0.296
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.400 | 0.577 | 0.485 | 0.309 | 139.509 | 33/39 | 0.747 | 26 | 11 (0) | 111 (69) | 22/3/8/6 |
| NET | 0.639 | 0.780 | 0.833 | 0.408 | 5.615 | 39/39 | 0.827 | 43 | 54 (44) | 136 (119) | 39/0/0/0 |
| CC | 0.144 | 0.170 | 0.116 | 0.096 | 271.640 | 25/39 | 0.391 | 7 | 31 (0) | 116 (103) | 12/8/5/14 |
| ED | 0.184 | 0.342 | 0.204 | 0.118 | 208.785 | 15/39 | 0.456 | 7 | 17 (0) | 37 (30) | 10/3/2/24 |
| TC | 0.752 | 0.922 | 0.904 | 0.415 | 4.665 | 39/39 | 0.903 | 41 | 5 (4) | 98 (89) | 39/0/0/0 |
| WT | 0.790 | 0.966 | 0.919 | 0.431 | 3.837 | 39/39 | 0.919 | 41 | 0 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 11 (specks 0, small 0, islands 11; in tumour 11, touching own GT 4; under NET 7, ET 4) · missed 111 (specks 69, small 24, lesions 18; predicted as NET 75, BG 32, ET 2, ED 1, CC 1) · fragmented lesions 4 (+5 pieces)
- **NET**: FP 54 (specks 44, small 7, islands 3; in tumour 48, touching own GT 6; under ET 21, CC 18, BG 6, NET 5, ED 4) · missed 136 (specks 119, small 13, lesions 4; predicted as BG 65, NET 37, ET 20, CC 7, ED 7) · fragmented lesions 6 (+6 pieces)
- **CC**: FP 31 (specks 0, small 1, islands 30; in tumour 31, touching own GT 11; under NET 17, CC 11, ET 3) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 69, ET 20, BG 14, ED 13) · fragmented lesions 2 (+11 pieces)
- **ED**: FP 17 (specks 0, small 0, islands 17; in tumour 17, touching own GT 3; under NET 16, ED 1) · missed 37 (specks 30, small 4, lesions 3; predicted as BG 14, NET 12, ET 10, ED 1) · fragmented lesions 2 (+3 pieces)
- **TC**: FP 5 (specks 4, small 1, islands 0; in tumour 3, touching own GT 1; under ED 2, BG 2, NET 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 70, NET 17, ED 11) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 44, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00144-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00133-000, BraTS-PED-00019-000, BraTS-PED-00008-000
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
