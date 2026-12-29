# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep055.pt` (epoch 55) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.452** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.556 · F1 (2026) 0.435 · global Dice 0.552 · global NSD 0.249
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.374 | 0.503 | 0.470 | 0.293 | 137.258 | 34/39 | 0.746 | 24 | 23 (0) | 113 (69) | 25/4/5/5 |
| NET | 0.595 | 0.751 | 0.807 | 0.349 | 6.274 | 39/39 | 0.810 | 41 | 105 (85) | 138 (120) | 39/0/0/0 |
| CC | 0.098 | 0.125 | 0.114 | 0.080 | 293.514 | 32/39 | 0.509 | 7 | 60 (0) | 116 (103) | 14/15/3/7 |
| ED | 0.077 | 0.163 | 0.120 | 0.049 | 279.071 | 19/39 | 0.433 | 6 | 30 (0) | 38 (30) | 7/7/5/20 |
| TC | 0.719 | 0.874 | 0.891 | 0.352 | 5.102 | 39/39 | 0.895 | 40 | 14 (8) | 99 (89) | 39/0/0/0 |
| WT | 0.745 | 0.919 | 0.912 | 0.372 | 3.793 | 39/39 | 0.915 | 41 | 7 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 23 (specks 0, small 0, islands 23; in tumour 19, touching own GT 0; under NET 19, BG 4) · missed 113 (specks 69, small 24, lesions 20; predicted as NET 77, BG 27, ET 6, CC 2, ED 1) · fragmented lesions 0 (+0 pieces)
- **NET**: FP 105 (specks 85, small 9, islands 11; in tumour 78, touching own GT 14; under CC 49, BG 27, ED 13, NET 13, ET 3) · missed 138 (specks 120, small 13, lesions 5; predicted as NET 48, BG 44, ET 30, CC 9, ED 7) · fragmented lesions 10 (+14 pieces)
- **CC**: FP 60 (specks 0, small 1, islands 59; in tumour 54, touching own GT 6; under NET 42, BG 6, CC 6, ET 5, ED 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 62, ET 28, ED 13, BG 13) · fragmented lesions 2 (+6 pieces)
- **ED**: FP 30 (specks 0, small 0, islands 30; in tumour 26, touching own GT 4; under NET 22, ED 4, BG 4) · missed 38 (specks 30, small 4, lesions 4; predicted as BG 12, ET 12, NET 12, ED 2) · fragmented lesions 1 (+4 pieces)
- **TC**: FP 14 (specks 8, small 1, islands 5; in tumour 6, touching own GT 6; under BG 8, NET 5, ED 1) · missed 99 (specks 89, small 4, lesions 6; predicted as BG 55, NET 32, ED 11, ET 1) · fragmented lesions 3 (+6 pieces)
- **WT**: FP 7 (specks 0, small 0, islands 7; in tumour 0, touching own GT 1; under BG 7) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 2) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00078-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00035-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- TC: BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00133-000, BraTS-PED-00127-000, BraTS-PED-00150-000
- WT: BraTS-PED-00185-000, BraTS-PED-00117-000, BraTS-PED-00008-000, BraTS-PED-00144-000, BraTS-PED-00150-000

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
