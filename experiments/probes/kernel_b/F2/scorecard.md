# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/F2/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.504** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.653 · F1 (2026) 0.494 · global Dice 0.571 · global NSD 0.288
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.421 | 0.578 | 0.501 | 0.319 | 125.469 | 31/39 | 0.749 | 24 | 7 (0) | 113 (68) | 22/1/8/8 |
| NET | 0.683 | 0.901 | 0.825 | 0.396 | 5.625 | 39/39 | 0.823 | 42 | 3 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.143 | 0.156 | 0.115 | 0.089 | 271.621 | 25/39 | 0.405 | 7 | 37 (0) | 116 (103) | 13/8/4/14 |
| ED | 0.175 | 0.374 | 0.173 | 0.100 | 229.289 | 17/39 | 0.440 | 7 | 11 (0) | 37 (30) | 9/5/3/22 |
| TC | 0.755 | 0.944 | 0.897 | 0.401 | 4.645 | 39/39 | 0.894 | 41 | 0 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.790 | 0.966 | 0.917 | 0.421 | 3.703 | 39/39 | 0.917 | 41 | 0 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 7 (specks 0, small 0, islands 7; in tumour 7, touching own GT 2; under NET 5, ET 2) · missed 113 (specks 68, small 24, lesions 21; predicted as NET 81, BG 28, ET 2, ED 1, CC 1) · fragmented lesions 1 (+2 pieces)
- **NET**: FP 3 (specks 0, small 0, islands 3; in tumour 3, touching own GT 0; under CC 3) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 56, NET 46, ET 22, ED 8, CC 5) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 37 (specks 0, small 0, islands 37; in tumour 36, touching own GT 10; under NET 21, CC 10, ET 4, ED 1, BG 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 61, ET 26, ED 16, BG 13) · fragmented lesions 2 (+10 pieces)
- **ED**: FP 11 (specks 0, small 0, islands 11; in tumour 11, touching own GT 0; under NET 10, ET 1) · missed 37 (specks 30, small 4, lesions 3; predicted as NET 12, BG 12, ET 12, ED 1) · fragmented lesions 0 (+0 pieces)
- **TC**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 58, NET 27, ED 12, ET 1) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 2, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00185-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- TC: BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00133-000
- WT: BraTS-PED-00185-000, BraTS-PED-00099-000, BraTS-PED-00008-000, BraTS-PED-00117-000, BraTS-PED-00144-000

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
