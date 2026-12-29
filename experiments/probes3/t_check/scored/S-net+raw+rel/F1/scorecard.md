# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F1/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.474** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.592 · F1 (2026) 0.449 · global Dice 0.560 · global NSD 0.271
**Rare score 0.261** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.426 | 0.545 | 0.521 | 0.284 | 98.999 | 44/52 | 0.690 | 43 | 23 (0) | 223 (162) | 34/6/4/8 |
| NET | 0.633 | 0.779 | 0.771 | 0.378 | 23.702 | 52/52 | 0.802 | 53 | 16 (0) | 226 (185) | 52/0/0/0 |
| CC | 0.149 | 0.192 | 0.160 | 0.099 | 270.208 | 39/52 | 0.508 | 19 | 85 (0) | 139 (117) | 19/17/3/13 |
| ED | 0.083 | 0.294 | 0.174 | 0.076 | 259.208 | 25/52 | 0.486 | 10 | 10 (0) | 126 (112) | 9/5/11/27 |
| TC | 0.667 | 0.852 | 0.855 | 0.383 | 16.480 | 52/52 | 0.874 | 52 | 7 (0) | 146 (123) | 52/0/0/0 |
| WT | 0.737 | 0.888 | 0.879 | 0.403 | 15.733 | 52/52 | 0.899 | 52 | 7 (0) | 59 (48) | 52/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 23 (specks 0, small 0, islands 23; in tumour 17, touching own GT 3; under NET 15, BG 6, ET 2) · missed 223 (specks 162, small 34, lesions 27; predicted as NET 115, BG 69, ET 30, ED 5, CC 4) · fragmented lesions 3 (+3 pieces)
- **NET**: FP 16 (specks 0, small 0, islands 16; in tumour 5, touching own GT 2; under BG 11, ED 2, CC 2, NET 1) · missed 226 (specks 185, small 30, lesions 11; predicted as BG 86, ET 52, NET 49, ED 30, CC 9) · fragmented lesions 3 (+3 pieces)
- **CC**: FP 85 (specks 0, small 0, islands 85; in tumour 67, touching own GT 6; under NET 52, BG 19, CC 6, ET 5, ED 3) · missed 139 (specks 117, small 11, lesions 11; predicted as ET 50, NET 50, BG 22, ED 14, CC 3) · fragmented lesions 2 (+8 pieces)
- **ED**: FP 10 (specks 0, small 0, islands 10; in tumour 9, touching own GT 0; under NET 9, BG 1) · missed 126 (specks 112, small 5, lesions 9; predicted as NET 41, BG 38, ET 30, ED 10, CC 7) · fragmented lesions 0 (+0 pieces)
- **TC**: FP 7 (specks 0, small 0, islands 7; in tumour 1, touching own GT 1; under BG 6, NET 1) · missed 146 (specks 123, small 14, lesions 9; predicted as BG 95, ED 24, NET 23, ET 4) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 7 (specks 0, small 0, islands 7; in tumour 1, touching own GT 1; under BG 6, NET 1) · missed 59 (specks 48, small 5, lesions 6; predicted as BG 58, ET 1) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00037-000, BraTS-PED-00039-000, BraTS-PED-00066-000, BraTS-PED-00071-000, BraTS-PED-00115-000
- NET: BraTS-PED-00019-000, BraTS-PED-00164-000, BraTS-PED-00005-000, BraTS-PED-00021-000, BraTS-PED-00125-000
- CC: BraTS-PED-00005-000, BraTS-PED-00021-000, BraTS-PED-00025-000, BraTS-PED-00030-000, BraTS-PED-00035-000
- ED: BraTS-PED-00010-000, BraTS-PED-00025-000, BraTS-PED-00035-000, BraTS-PED-00039-000, BraTS-PED-00048-000
- TC: BraTS-PED-00164-000, BraTS-PED-00005-000, BraTS-PED-00125-000, BraTS-PED-00092-000, BraTS-PED-00037-000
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
