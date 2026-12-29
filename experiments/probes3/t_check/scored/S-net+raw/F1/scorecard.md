# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F1/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.478** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.593 · F1 (2026) 0.454 · global Dice 0.567 · global NSD 0.273
**Rare score 0.269** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.424 | 0.543 | 0.522 | 0.284 | 98.995 | 44/52 | 0.690 | 43 | 24 (0) | 223 (162) | 34/6/4/8 |
| NET | 0.643 | 0.792 | 0.770 | 0.377 | 16.725 | 52/52 | 0.786 | 53 | 12 (0) | 226 (186) | 52/0/0/0 |
| CC | 0.167 | 0.203 | 0.170 | 0.102 | 258.983 | 38/52 | 0.486 | 19 | 76 (0) | 139 (118) | 20/16/2/14 |
| ED | 0.090 | 0.292 | 0.209 | 0.091 | 244.419 | 25/52 | 0.530 | 11 | 14 (0) | 125 (112) | 10/5/10/27 |
| TC | 0.664 | 0.841 | 0.851 | 0.382 | 16.700 | 52/52 | 0.871 | 52 | 10 (0) | 146 (123) | 52/0/0/0 |
| WT | 0.737 | 0.888 | 0.879 | 0.403 | 15.733 | 52/52 | 0.899 | 52 | 7 (0) | 59 (48) | 52/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 24 (specks 0, small 0, islands 24; in tumour 17, touching own GT 3; under NET 15, BG 7, ET 2) · missed 223 (specks 162, small 34, lesions 27; predicted as NET 115, BG 69, ET 31, ED 4, CC 4) · fragmented lesions 3 (+3 pieces)
- **NET**: FP 12 (specks 0, small 0, islands 12; in tumour 7, touching own GT 4; under BG 5, ED 3, NET 3, CC 1) · missed 226 (specks 186, small 30, lesions 10; predicted as BG 86, ET 50, NET 49, ED 30, CC 11) · fragmented lesions 5 (+5 pieces)
- **CC**: FP 76 (specks 0, small 0, islands 76; in tumour 62, touching own GT 8; under NET 46, BG 15, CC 7, ET 7, ED 1) · missed 139 (specks 118, small 11, lesions 10; predicted as ET 50, NET 49, BG 22, ED 15, CC 3) · fragmented lesions 3 (+9 pieces)
- **ED**: FP 14 (specks 0, small 0, islands 14; in tumour 13, touching own GT 4; under NET 10, ED 3, BG 1) · missed 125 (specks 112, small 5, lesions 8; predicted as NET 40, BG 38, ET 28, ED 10, CC 9) · fragmented lesions 2 (+4 pieces)
- **TC**: FP 10 (specks 0, small 0, islands 10; in tumour 4, touching own GT 2; under BG 6, ED 2, NET 2) · missed 146 (specks 123, small 14, lesions 9; predicted as BG 95, ED 24, NET 24, ET 3) · fragmented lesions 2 (+2 pieces)
- **WT**: FP 7 (specks 0, small 0, islands 7; in tumour 1, touching own GT 1; under BG 6, NET 1) · missed 59 (specks 48, small 5, lesions 6; predicted as BG 58, NET 1) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00037-000, BraTS-PED-00039-000, BraTS-PED-00066-000, BraTS-PED-00071-000, BraTS-PED-00115-000
- NET: BraTS-PED-00164-000, BraTS-PED-00019-000, BraTS-PED-00021-000, BraTS-PED-00005-000, BraTS-PED-00091-000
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
