# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F1/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.488** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.607 · F1 (2026) 0.460 · global Dice 0.572 · global NSD 0.285
**Rare score 0.285** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.418 | 0.538 | 0.544 | 0.341 | 92.913 | 43/52 | 0.718 | 41 | 25 (0) | 225 (163) | 33/5/5/9 |
| NET | 0.649 | 0.811 | 0.776 | 0.388 | 17.039 | 52/52 | 0.791 | 53 | 7 (0) | 226 (186) | 52/0/0/0 |
| CC | 0.188 | 0.231 | 0.174 | 0.104 | 242.433 | 33/52 | 0.497 | 15 | 46 (0) | 143 (120) | 19/11/3/19 |
| ED | 0.103 | 0.331 | 0.209 | 0.091 | 231.159 | 25/52 | 0.523 | 10 | 17 (0) | 126 (114) | 11/5/9/27 |
| TC | 0.663 | 0.844 | 0.850 | 0.381 | 16.931 | 52/52 | 0.870 | 52 | 9 (0) | 146 (123) | 52/0/0/0 |
| WT | 0.737 | 0.888 | 0.879 | 0.403 | 15.733 | 52/52 | 0.899 | 52 | 7 (0) | 59 (48) | 52/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 25 (specks 0, small 0, islands 25; in tumour 17, touching own GT 3; under NET 14, BG 8, ET 2, ED 1) · missed 225 (specks 163, small 34, lesions 28; predicted as NET 130, BG 69, ET 20, ED 4, CC 2) · fragmented lesions 3 (+3 pieces)
- **NET**: FP 7 (specks 0, small 0, islands 7; in tumour 3, touching own GT 1; under BG 4, CC 1, ED 1, NET 1) · missed 226 (specks 186, small 30, lesions 10; predicted as BG 86, NET 64, ET 33, ED 32, CC 11) · fragmented lesions 2 (+2 pieces)
- **CC**: FP 46 (specks 0, small 1, islands 45; in tumour 37, touching own GT 8; under NET 23, BG 9, CC 7, ET 6, ED 1) · missed 143 (specks 120, small 13, lesions 10; predicted as NET 59, ET 43, BG 22, ED 16, CC 3) · fragmented lesions 2 (+8 pieces)
- **ED**: FP 17 (specks 0, small 0, islands 17; in tumour 15, touching own GT 5; under NET 12, ED 3, BG 2) · missed 126 (specks 114, small 5, lesions 7; predicted as NET 49, BG 38, ET 24, ED 10, CC 5) · fragmented lesions 3 (+5 pieces)
- **TC**: FP 9 (specks 0, small 0, islands 9; in tumour 2, touching own GT 1; under BG 7, ED 1, NET 1) · missed 146 (specks 123, small 14, lesions 9; predicted as BG 95, NET 26, ED 24, ET 1) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 7 (specks 0, small 0, islands 7; in tumour 1, touching own GT 1; under BG 6, NET 1) · missed 59 (specks 48, small 5, lesions 6; predicted as BG 58, NET 1) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00037-000, BraTS-PED-00039-000, BraTS-PED-00066-000, BraTS-PED-00071-000, BraTS-PED-00115-000
- NET: BraTS-PED-00164-000, BraTS-PED-00019-000, BraTS-PED-00005-000, BraTS-PED-00021-000, BraTS-PED-00125-000
- CC: BraTS-PED-00021-000, BraTS-PED-00030-000, BraTS-PED-00035-000, BraTS-PED-00037-000, BraTS-PED-00039-000
- ED: BraTS-PED-00010-000, BraTS-PED-00025-000, BraTS-PED-00035-000, BraTS-PED-00039-000, BraTS-PED-00048-000
- TC: BraTS-PED-00164-000, BraTS-PED-00005-000, BraTS-PED-00125-000, BraTS-PED-00163-000, BraTS-PED-00092-000
- WT: BraTS-PED-00164-000, BraTS-PED-00005-000, BraTS-PED-00125-000, BraTS-PED-00037-000, BraTS-PED-00185-000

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
