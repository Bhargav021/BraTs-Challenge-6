# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/R5/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.476** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.620 · F1 (2026) 0.475 · global Dice 0.560 · global NSD 0.249
**Rare score 0.232** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.367 | 0.462 | 0.419 | 0.222 | 140.916 | 36/39 | 0.646 | 27 | 24 (0) | 110 (68) | 28/6/2/3 |
| NET | 0.671 | 0.874 | 0.816 | 0.352 | 5.467 | 39/39 | 0.812 | 42 | 7 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.128 | 0.155 | 0.126 | 0.094 | 264.731 | 30/39 | 0.388 | 11 | 48 (0) | 112 (101) | 13/13/4/9 |
| ED | 0.141 | 0.325 | 0.196 | 0.091 | 239.735 | 16/39 | 0.534 | 6 | 8 (0) | 38 (30) | 7/4/5/23 |
| TC | 0.753 | 0.940 | 0.892 | 0.356 | 4.365 | 39/39 | 0.890 | 41 | 1 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.788 | 0.962 | 0.913 | 0.377 | 3.351 | 39/39 | 0.914 | 41 | 1 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 24 (specks 0, small 0, islands 24; in tumour 23, touching own GT 0; under NET 23, BG 1) · missed 110 (specks 68, small 23, lesions 19; predicted as NET 66, BG 28, ET 14, ED 1, CC 1) · fragmented lesions 2 (+2 pieces)
- **NET**: FP 7 (specks 0, small 0, islands 7; in tumour 5, touching own GT 1; under ED 2, CC 2, BG 2, NET 1) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 66, NET 29, ET 25, CC 9, ED 8) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 48 (specks 0, small 1, islands 47; in tumour 42, touching own GT 6; under NET 30, BG 7, ET 5, CC 4, ED 2) · missed 112 (specks 101, small 3, lesions 8; predicted as NET 57, ET 27, BG 12, CC 8, ED 8) · fragmented lesions 2 (+6 pieces)
- **ED**: FP 8 (specks 0, small 0, islands 8; in tumour 8, touching own GT 1; under NET 7, ED 1) · missed 38 (specks 30, small 4, lesions 4; predicted as BG 15, NET 10, ET 9, CC 3, ED 1) · fragmented lesions 1 (+1 pieces)
- **TC**: FP 1 (specks 0, small 0, islands 1; in tumour 0, touching own GT 0; under BG 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 63, NET 21, ED 13, ET 1) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 1 (specks 0, small 0, islands 1; in tumour 0, touching own GT 0; under BG 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 2) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00140-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00035-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00019-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00099-000, BraTS-PED-00117-000
- WT: BraTS-PED-00099-000, BraTS-PED-00117-000, BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00144-000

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
