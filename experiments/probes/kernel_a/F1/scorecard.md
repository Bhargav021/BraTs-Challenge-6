# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/F1/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.507** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.648 · F1 (2026) 0.483 · global Dice 0.575 · global NSD 0.300
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.430 | 0.634 | 0.533 | 0.333 | 116.606 | 30/39 | 0.769 | 24 | 6 (0) | 113 (69) | 22/0/8/9 |
| NET | 0.683 | 0.902 | 0.834 | 0.422 | 5.774 | 39/39 | 0.827 | 42 | 2 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.138 | 0.155 | 0.120 | 0.094 | 275.256 | 26/39 | 0.451 | 7 | 45 (0) | 116 (103) | 13/9/4/13 |
| ED | 0.102 | 0.294 | 0.145 | 0.078 | 257.664 | 15/39 | 0.457 | 5 | 9 (0) | 39 (30) | 6/3/6/24 |
| TC | 0.755 | 0.944 | 0.900 | 0.427 | 4.812 | 39/39 | 0.897 | 41 | 0 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.789 | 0.957 | 0.918 | 0.445 | 3.809 | 39/39 | 0.918 | 41 | 1 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 6 (specks 0, small 0, islands 6; in tumour 6, touching own GT 2; under NET 4, ET 2) · missed 113 (specks 69, small 24, lesions 20; predicted as NET 79, BG 30, ET 2, ED 1, CC 1) · fragmented lesions 1 (+2 pieces)
- **NET**: FP 2 (specks 0, small 0, islands 2; in tumour 2, touching own GT 0; under CC 2) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 61, NET 45, ET 22, CC 9) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 45 (specks 0, small 0, islands 45; in tumour 44, touching own GT 11; under NET 28, CC 11, ET 5, BG 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 63, ET 26, BG 16, ED 11) · fragmented lesions 2 (+11 pieces)
- **ED**: FP 9 (specks 0, small 0, islands 9; in tumour 9, touching own GT 1; under NET 8, ED 1) · missed 39 (specks 30, small 4, lesions 5; predicted as NET 14, BG 12, ET 12, ED 1) · fragmented lesions 1 (+1 pieces)
- **TC**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 68, NET 26, ED 4) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 1 (specks 0, small 0, islands 1; in tumour 1, touching own GT 1; under NET 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 2, ED 1) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00144-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00185-000, BraTS-PED-00019-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00099-000
- WT: BraTS-PED-00185-000, BraTS-PED-00099-000, BraTS-PED-00008-000, BraTS-PED-00144-000, BraTS-PED-00140-000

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
