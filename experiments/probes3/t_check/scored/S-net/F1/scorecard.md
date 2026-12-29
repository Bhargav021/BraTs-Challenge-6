# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F1/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.476** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.597 · F1 (2026) 0.455 · global Dice 0.562 · global NSD 0.270
**Rare score 0.265** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.417 | 0.530 | 0.508 | 0.271 | 105.023 | 45/52 | 0.691 | 43 | 24 (0) | 223 (162) | 34/7/4/7 |
| NET | 0.645 | 0.802 | 0.768 | 0.374 | 16.885 | 52/52 | 0.783 | 53 | 9 (0) | 226 (186) | 52/0/0/0 |
| CC | 0.162 | 0.194 | 0.161 | 0.099 | 259.113 | 38/52 | 0.492 | 16 | 64 (0) | 142 (120) | 20/16/2/14 |
| ED | 0.103 | 0.322 | 0.207 | 0.090 | 231.205 | 25/52 | 0.518 | 10 | 17 (0) | 126 (114) | 11/5/9/27 |
| TC | 0.665 | 0.846 | 0.850 | 0.380 | 16.822 | 52/52 | 0.869 | 52 | 8 (0) | 146 (123) | 52/0/0/0 |
| WT | 0.737 | 0.888 | 0.879 | 0.403 | 15.733 | 52/52 | 0.899 | 52 | 7 (0) | 59 (48) | 52/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 24 (specks 0, small 0, islands 24; in tumour 18, touching own GT 2; under NET 16, BG 6, ET 1, ED 1) · missed 223 (specks 162, small 34, lesions 27; predicted as NET 114, BG 69, ET 30, CC 6, ED 4) · fragmented lesions 2 (+2 pieces)
- **NET**: FP 9 (specks 0, small 0, islands 9; in tumour 4, touching own GT 2; under BG 5, ED 2, CC 1, NET 1) · missed 226 (specks 186, small 30, lesions 10; predicted as BG 85, ET 54, NET 47, ED 26, CC 14) · fragmented lesions 3 (+3 pieces)
- **CC**: FP 64 (specks 0, small 0, islands 64; in tumour 56, touching own GT 4; under NET 43, BG 8, ET 8, CC 4, ED 1) · missed 142 (specks 120, small 12, lesions 10; predicted as ET 54, NET 52, BG 22, ED 11, CC 3) · fragmented lesions 2 (+4 pieces)
- **ED**: FP 17 (specks 0, small 0, islands 17; in tumour 16, touching own GT 6; under NET 12, ED 4, BG 1) · missed 126 (specks 114, small 5, lesions 7; predicted as NET 40, BG 38, ET 31, ED 10, CC 7) · fragmented lesions 4 (+6 pieces)
- **TC**: FP 8 (specks 0, small 0, islands 8; in tumour 2, touching own GT 1; under BG 6, ED 1, NET 1) · missed 146 (specks 123, small 14, lesions 9; predicted as BG 95, ED 24, NET 24, ET 3) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 7 (specks 0, small 0, islands 7; in tumour 1, touching own GT 1; under BG 6, NET 1) · missed 59 (specks 48, small 5, lesions 6; predicted as BG 58, NET 1) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00025-000, BraTS-PED-00037-000, BraTS-PED-00039-000, BraTS-PED-00066-000, BraTS-PED-00071-000
- NET: BraTS-PED-00164-000, BraTS-PED-00019-000, BraTS-PED-00021-000, BraTS-PED-00005-000, BraTS-PED-00125-000
- CC: BraTS-PED-00021-000, BraTS-PED-00025-000, BraTS-PED-00030-000, BraTS-PED-00035-000, BraTS-PED-00037-000
- ED: BraTS-PED-00010-000, BraTS-PED-00025-000, BraTS-PED-00035-000, BraTS-PED-00039-000, BraTS-PED-00048-000
- TC: BraTS-PED-00164-000, BraTS-PED-00005-000, BraTS-PED-00125-000, BraTS-PED-00092-000, BraTS-PED-00163-000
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
