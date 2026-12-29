# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.488** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.625 · F1 (2026) 0.475 · global Dice 0.560 · global NSD 0.279
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.350 | 0.519 | 0.449 | 0.272 | 145.719 | 32/39 | 0.743 | 21 | 9 (0) | 116 (69) | 21/2/9/7 |
| NET | 0.660 | 0.874 | 0.822 | 0.392 | 14.481 | 39/39 | 0.839 | 42 | 4 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.141 | 0.141 | 0.104 | 0.086 | 282.429 | 24/39 | 0.376 | 6 | 36 (0) | 117 (103) | 13/7/4/15 |
| ED | 0.170 | 0.326 | 0.171 | 0.093 | 219.638 | 16/39 | 0.402 | 7 | 15 (0) | 37 (30) | 10/4/2/23 |
| TC | 0.746 | 0.935 | 0.897 | 0.406 | 4.761 | 39/39 | 0.897 | 41 | 1 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.780 | 0.953 | 0.914 | 0.423 | 4.018 | 39/39 | 0.914 | 41 | 2 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 9 (specks 0, small 0, islands 9; in tumour 7, touching own GT 3; under NET 4, ET 3, BG 2) · missed 116 (specks 69, small 24, lesions 23; predicted as NET 85, BG 30, ED 1) · fragmented lesions 2 (+3 pieces)
- **NET**: FP 4 (specks 0, small 0, islands 4; in tumour 2, touching own GT 0; under ED 2, BG 2) · missed 137 (specks 120, small 12, lesions 5; predicted as BG 66, NET 42, ET 14, ED 8, CC 7) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 36 (specks 0, small 1, islands 35; in tumour 35, touching own GT 11; under NET 19, CC 11, ET 5, BG 1) · missed 117 (specks 103, small 5, lesions 9; predicted as NET 74, BG 15, ET 14, ED 14) · fragmented lesions 2 (+11 pieces)
- **ED**: FP 15 (specks 0, small 0, islands 15; in tumour 15, touching own GT 2; under NET 14, ED 1) · missed 37 (specks 30, small 4, lesions 3; predicted as BG 20, ET 9, NET 8) · fragmented lesions 1 (+2 pieces)
- **TC**: FP 1 (specks 0, small 0, islands 1; in tumour 0, touching own GT 0; under BG 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 69, NET 17, ED 12) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 2 (specks 0, small 0, islands 2; in tumour 1, touching own GT 1; under ED 1, BG 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 2) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00089-000, BraTS-PED-00185-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00185-000, BraTS-PED-00133-000, BraTS-PED-00144-000, BraTS-PED-00008-000, BraTS-PED-00140-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00133-000, BraTS-PED-00099-000, BraTS-PED-00117-000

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
