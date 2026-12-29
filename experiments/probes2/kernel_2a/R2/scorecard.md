# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/R2/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.471** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.602 · F1 (2026) 0.463 · global Dice 0.559 · global NSD 0.250
**Rare score 0.218** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.398 | 0.491 | 0.441 | 0.239 | 133.517 | 35/39 | 0.658 | 25 | 20 (0) | 112 (68) | 27/5/3/4 |
| NET | 0.664 | 0.878 | 0.825 | 0.363 | 5.126 | 39/39 | 0.821 | 42 | 5 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.115 | 0.156 | 0.132 | 0.094 | 273.138 | 29/39 | 0.438 | 12 | 47 (0) | 111 (100) | 13/12/4/10 |
| ED | 0.076 | 0.207 | 0.145 | 0.054 | 280.243 | 15/39 | 0.579 | 4 | 6 (0) | 40 (30) | 4/3/8/24 |
| TC | 0.746 | 0.926 | 0.897 | 0.367 | 5.682 | 39/39 | 0.896 | 41 | 2 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.781 | 0.957 | 0.913 | 0.384 | 5.064 | 39/39 | 0.913 | 41 | 1 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 20 (specks 0, small 0, islands 20; in tumour 19, touching own GT 1; under NET 19, BG 1) · missed 112 (specks 68, small 23, lesions 21; predicted as NET 74, BG 27, ET 8, CC 2, ED 1) · fragmented lesions 1 (+1 pieces)
- **NET**: FP 5 (specks 0, small 0, islands 5; in tumour 3, touching own GT 0; under ED 2, BG 2, CC 1) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 52, NET 44, ET 28, CC 9, ED 4) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 47 (specks 0, small 0, islands 47; in tumour 40, touching own GT 3; under NET 31, BG 7, ET 4, CC 3, ED 2) · missed 111 (specks 100, small 3, lesions 8; predicted as NET 57, ET 31, BG 13, CC 6, ED 4) · fragmented lesions 2 (+3 pieces)
- **ED**: FP 6 (specks 0, small 0, islands 6; in tumour 6, touching own GT 1; under NET 6) · missed 40 (specks 30, small 4, lesions 6; predicted as NET 14, BG 14, ET 7, CC 5) · fragmented lesions 1 (+1 pieces)
- **TC**: FP 2 (specks 0, small 0, islands 2; in tumour 1, touching own GT 0; under ED 1, BG 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 56, NET 34, ED 8) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 1 (specks 0, small 0, islands 1; in tumour 0, touching own GT 0; under BG 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 43, NET 2) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00116-000, BraTS-PED-00117-000
- NET: BraTS-PED-00019-000, BraTS-PED-00144-000, BraTS-PED-00099-000, BraTS-PED-00035-000, BraTS-PED-00140-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- ED: BraTS-PED-00008-000, BraTS-PED-00035-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- TC: BraTS-PED-00019-000, BraTS-PED-00144-000, BraTS-PED-00133-000, BraTS-PED-00008-000, BraTS-PED-00185-000
- WT: BraTS-PED-00008-000, BraTS-PED-00117-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00140-000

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
