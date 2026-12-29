# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F3/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.492** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.607 · F1 (2026) 0.466 · global Dice 0.596 · global NSD 0.275
**Rare score 0.296** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.471 | 0.614 | 0.599 | 0.340 | 79.083 | 40/52 | 0.745 | 37 | 19 (0) | 130 (85) | 33/4/3/12 |
| NET | 0.607 | 0.789 | 0.793 | 0.360 | 12.421 | 52/52 | 0.810 | 52 | 11 (0) | 318 (256) | 51/0/1/0 |
| CC | 0.145 | 0.211 | 0.236 | 0.140 | 225.425 | 32/52 | 0.529 | 18 | 59 (0) | 145 (101) | 16/9/7/20 |
| ED | 0.077 | 0.245 | 0.203 | 0.073 | 249.374 | 20/52 | 0.610 | 10 | 14 (0) | 154 (126) | 7/6/7/32 |
| TC | 0.738 | 0.879 | 0.863 | 0.359 | 13.125 | 52/52 | 0.882 | 52 | 7 (0) | 89 (74) | 51/0/1/0 |
| WT | 0.760 | 0.902 | 0.881 | 0.377 | 12.090 | 52/52 | 0.896 | 53 | 7 (0) | 53 (43) | 51/0/1/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 19 (specks 0, small 0, islands 19; in tumour 15, touching own GT 7; under NET 10, ET 5, BG 4) · missed 130 (specks 85, small 28, lesions 17; predicted as NET 76, BG 33, ET 16, CC 5) · fragmented lesions 4 (+8 pieces)
- **NET**: FP 11 (specks 0, small 0, islands 11; in tumour 5, touching own GT 5; under BG 6, NET 4, ED 1) · missed 318 (specks 256, small 39, lesions 23; predicted as ET 112, BG 86, NET 69, CC 34, ED 17) · fragmented lesions 4 (+5 pieces)
- **CC**: FP 59 (specks 0, small 0, islands 59; in tumour 57, touching own GT 23; under NET 31, CC 23, ET 3, BG 2) · missed 145 (specks 101, small 24, lesions 20; predicted as ET 68, NET 54, BG 15, CC 8) · fragmented lesions 5 (+26 pieces)
- **ED**: FP 14 (specks 0, small 0, islands 14; in tumour 12, touching own GT 2; under NET 10, BG 2, ED 2) · missed 154 (specks 126, small 16, lesions 12; predicted as NET 67, BG 37, ET 27, CC 18, ED 5) · fragmented lesions 3 (+3 pieces)
- **TC**: FP 7 (specks 0, small 0, islands 7; in tumour 2, touching own GT 2; under BG 5, NET 1, ED 1) · missed 89 (specks 74, small 6, lesions 9; predicted as BG 52, NET 23, ED 14) · fragmented lesions 2 (+2 pieces)
- **WT**: FP 7 (specks 0, small 0, islands 7; in tumour 2, touching own GT 2; under BG 5, NET 1, ED 1) · missed 53 (specks 43, small 4, lesions 6; predicted as BG 46, NET 7) · fragmented lesions 2 (+2 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00058-000, BraTS-PED-00065-000, BraTS-PED-00137-000, BraTS-PED-00144-000
- NET: BraTS-PED-00152-000, BraTS-PED-00155-000, BraTS-PED-00095-000, BraTS-PED-00028-000, BraTS-PED-00170-000
- CC: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00033-000, BraTS-PED-00058-000, BraTS-PED-00085-000
- ED: BraTS-PED-00036-000, BraTS-PED-00065-000, BraTS-PED-00085-000, BraTS-PED-00130-000, BraTS-PED-00139-000
- TC: BraTS-PED-00152-000, BraTS-PED-00095-000, BraTS-PED-00155-000, BraTS-PED-00144-000, BraTS-PED-00153-000
- WT: BraTS-PED-00152-000, BraTS-PED-00095-000, BraTS-PED-00155-000, BraTS-PED-00153-000, BraTS-PED-00151-000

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
