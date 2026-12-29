# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep070.pt` (epoch 70) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.468** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.574 · F1 (2026) 0.452 · global Dice 0.560 · global NSD 0.270
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.417 | 0.536 | 0.481 | 0.300 | 126.392 | 34/39 | 0.709 | 28 | 23 (0) | 109 (68) | 26/4/4/5 |
| NET | 0.588 | 0.728 | 0.822 | 0.383 | 5.655 | 39/39 | 0.823 | 43 | 89 (77) | 136 (119) | 39/0/0/0 |
| CC | 0.147 | 0.174 | 0.138 | 0.099 | 271.009 | 25/39 | 0.441 | 8 | 40 (0) | 115 (103) | 13/8/4/14 |
| ED | 0.072 | 0.155 | 0.111 | 0.055 | 289.050 | 21/39 | 0.463 | 6 | 27 (0) | 38 (30) | 7/9/5/18 |
| TC | 0.719 | 0.906 | 0.894 | 0.383 | 4.826 | 39/39 | 0.894 | 41 | 6 (3) | 98 (89) | 39/0/0/0 |
| WT | 0.768 | 0.944 | 0.915 | 0.400 | 3.860 | 39/39 | 0.916 | 41 | 3 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 23 (specks 0, small 0, islands 23; in tumour 23, touching own GT 2; under NET 22, ET 1) · missed 109 (specks 68, small 24, lesions 17; predicted as NET 74, BG 29, ET 5, ED 1) · fragmented lesions 2 (+2 pieces)
- **NET**: FP 89 (specks 77, small 6, islands 6; in tumour 84, touching own GT 20; under CC 39, ET 20, NET 20, ED 5, BG 5) · missed 136 (specks 119, small 13, lesions 4; predicted as BG 49, NET 47, ET 28, CC 6, ED 6) · fragmented lesions 11 (+20 pieces)
- **CC**: FP 40 (specks 0, small 0, islands 40; in tumour 39, touching own GT 13; under NET 24, CC 10, ET 3, BG 2, ED 1) · missed 115 (specks 103, small 5, lesions 7; predicted as NET 60, ET 22, BG 17, ED 16) · fragmented lesions 2 (+13 pieces)
- **ED**: FP 27 (specks 0, small 1, islands 26; in tumour 26, touching own GT 5; under NET 22, ED 3, BG 1, CC 1) · missed 38 (specks 30, small 4, lesions 4; predicted as BG 16, NET 12, ET 8, ED 2) · fragmented lesions 3 (+5 pieces)
- **TC**: FP 6 (specks 3, small 0, islands 3; in tumour 5, touching own GT 5; under NET 5, BG 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 59, NET 29, ED 9, ET 1) · fragmented lesions 3 (+5 pieces)
- **WT**: FP 3 (specks 0, small 0, islands 3; in tumour 2, touching own GT 2; under NET 2, BG 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 2, ED 1) · fragmented lesions 1 (+2 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00035-000
- CC: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- TC: BraTS-PED-00185-000, BraTS-PED-00019-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00133-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00117-000, BraTS-PED-00140-000, BraTS-PED-00144-000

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
