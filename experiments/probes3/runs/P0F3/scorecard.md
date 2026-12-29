# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F3/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.491** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.602 · F1 (2026) 0.464 · global Dice 0.592 · global NSD 0.280
**Rare score 0.292** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.467 | 0.616 | 0.592 | 0.368 | 81.477 | 39/52 | 0.740 | 37 | 13 (0) | 130 (85) | 32/3/4/13 |
| NET | 0.609 | 0.793 | 0.796 | 0.367 | 12.383 | 52/52 | 0.813 | 52 | 8 (0) | 318 (256) | 51/0/1/0 |
| CC | 0.139 | 0.199 | 0.234 | 0.141 | 225.533 | 32/52 | 0.540 | 15 | 60 (0) | 148 (101) | 16/9/7/20 |
| ED | 0.073 | 0.222 | 0.186 | 0.067 | 259.501 | 22/52 | 0.578 | 11 | 18 (0) | 153 (126) | 7/8/7/30 |
| TC | 0.738 | 0.879 | 0.863 | 0.359 | 13.187 | 52/52 | 0.882 | 52 | 7 (0) | 89 (74) | 51/0/1/0 |
| WT | 0.760 | 0.902 | 0.881 | 0.377 | 12.090 | 52/52 | 0.896 | 53 | 7 (0) | 53 (43) | 51/0/1/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 13 (specks 0, small 0, islands 13; in tumour 9, touching own GT 5; under ET 5, NET 4, BG 4) · missed 130 (specks 85, small 28, lesions 17; predicted as NET 86, BG 33, ET 8, CC 3) · fragmented lesions 4 (+5 pieces)
- **NET**: FP 8 (specks 0, small 0, islands 8; in tumour 2, touching own GT 1; under BG 6, NET 1, ED 1) · missed 318 (specks 256, small 39, lesions 23; predicted as ET 102, BG 86, NET 84, CC 28, ED 18) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 60 (specks 0, small 2, islands 58; in tumour 58, touching own GT 24; under NET 32, CC 23, ET 3, BG 2) · missed 148 (specks 101, small 26, lesions 21; predicted as NET 68, ET 58, BG 15, CC 7) · fragmented lesions 6 (+24 pieces)
- **ED**: FP 18 (specks 0, small 0, islands 18; in tumour 15, touching own GT 3; under NET 13, BG 3, ED 2) · missed 153 (specks 126, small 16, lesions 11; predicted as NET 67, BG 37, ET 26, CC 17, ED 6) · fragmented lesions 4 (+5 pieces)
- **TC**: FP 7 (specks 0, small 0, islands 7; in tumour 2, touching own GT 1; under BG 5, NET 1, ED 1) · missed 89 (specks 74, small 6, lesions 9; predicted as BG 52, NET 23, ED 14) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 7 (specks 0, small 0, islands 7; in tumour 2, touching own GT 2; under BG 5, NET 1, ED 1) · missed 53 (specks 43, small 4, lesions 6; predicted as BG 46, NET 6, ED 1) · fragmented lesions 2 (+2 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00058-000, BraTS-PED-00065-000, BraTS-PED-00137-000, BraTS-PED-00172-000
- NET: BraTS-PED-00152-000, BraTS-PED-00155-000, BraTS-PED-00095-000, BraTS-PED-00028-000, BraTS-PED-00170-000
- CC: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00033-000, BraTS-PED-00058-000, BraTS-PED-00085-000
- ED: BraTS-PED-00013-000, BraTS-PED-00036-000, BraTS-PED-00065-000, BraTS-PED-00085-000, BraTS-PED-00130-000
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
