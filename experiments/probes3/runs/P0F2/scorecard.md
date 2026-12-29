# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F2/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.495** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.633 · F1 (2026) 0.488 · global Dice 0.574 · global NSD 0.278
**Rare score 0.290** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.415 | 0.530 | 0.454 | 0.262 | 111.983 | 42/52 | 0.648 | 31 | 18 (0) | 110 (69) | 32/5/5/10 |
| NET | 0.655 | 0.820 | 0.794 | 0.384 | 14.384 | 52/52 | 0.816 | 51 | 10 (0) | 364 (329) | 52/0/0/0 |
| CC | 0.261 | 0.383 | 0.252 | 0.156 | 178.903 | 26/52 | 0.468 | 21 | 24 (0) | 159 (116) | 16/7/3/26 |
| ED | 0.107 | 0.303 | 0.196 | 0.073 | 212.935 | 20/52 | 0.412 | 11 | 17 (0) | 114 (86) | 13/1/6/32 |
| TC | 0.723 | 0.877 | 0.862 | 0.391 | 7.445 | 52/52 | 0.869 | 52 | 9 (0) | 159 (139) | 52/0/0/0 |
| WT | 0.769 | 0.888 | 0.884 | 0.403 | 7.347 | 52/52 | 0.893 | 52 | 11 (0) | 63 (46) | 52/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 18 (specks 0, small 0, islands 18; in tumour 17, touching own GT 5; under NET 12, ET 5, BG 1) · missed 110 (specks 69, small 24, lesions 17; predicted as NET 61, BG 42, ED 5, ET 1, CC 1) · fragmented lesions 3 (+5 pieces)
- **NET**: FP 10 (specks 0, small 0, islands 10; in tumour 1, touching own GT 1; under BG 9, ED 1) · missed 364 (specks 329, small 28, lesions 7; predicted as NET 163, BG 96, CC 51, ET 41, ED 13) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 24 (specks 0, small 0, islands 24; in tumour 20, touching own GT 2; under NET 16, BG 4, CC 2, ET 1, ED 1) · missed 159 (specks 116, small 32, lesions 11; predicted as NET 114, ET 25, BG 11, ED 6, CC 3) · fragmented lesions 2 (+3 pieces)
- **ED**: FP 17 (specks 0, small 0, islands 17; in tumour 8, touching own GT 7; under BG 9, ED 7, NET 1) · missed 114 (specks 86, small 9, lesions 19; predicted as NET 65, BG 40, ED 5, ET 3, CC 1) · fragmented lesions 2 (+7 pieces)
- **TC**: FP 9 (specks 0, small 0, islands 9; in tumour 0, touching own GT 1; under BG 9) · missed 159 (specks 139, small 15, lesions 5; predicted as BG 105, NET 44, ED 10) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 11 (specks 0, small 0, islands 11; in tumour 0, touching own GT 1; under BG 11) · missed 63 (specks 46, small 8, lesions 9; predicted as BG 56, NET 5, ED 2) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00015-000, BraTS-PED-00022-000, BraTS-PED-00046-000, BraTS-PED-00077-000, BraTS-PED-00121-000
- NET: BraTS-PED-00141-000, BraTS-PED-00100-000, BraTS-PED-00097-000, BraTS-PED-00146-000, BraTS-PED-00147-000
- CC: BraTS-PED-00015-000, BraTS-PED-00022-000, BraTS-PED-00043-000, BraTS-PED-00046-000, BraTS-PED-00068-000
- ED: BraTS-PED-00022-000, BraTS-PED-00026-000, BraTS-PED-00040-000, BraTS-PED-00046-000, BraTS-PED-00063-000
- TC: BraTS-PED-00141-000, BraTS-PED-00147-000, BraTS-PED-00015-000, BraTS-PED-00157-000, BraTS-PED-00136-000
- WT: BraTS-PED-00147-000, BraTS-PED-00157-000, BraTS-PED-00136-000, BraTS-PED-00188-000, BraTS-PED-00015-000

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
