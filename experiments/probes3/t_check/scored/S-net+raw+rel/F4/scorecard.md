# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F4/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 51 · failed 0

**Checkpoint score 0.491** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.594 · F1 (2026) 0.438 · global Dice 0.584 · global NSD 0.296
**Rare score 0.266** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.326 | 0.512 | 0.561 | 0.325 | 101.338 | 42/51 | 0.772 | 35 | 9 (0) | 179 (114) | 33/2/7/9 |
| NET | 0.591 | 0.806 | 0.794 | 0.403 | 7.195 | 51/51 | 0.780 | 55 | 7 (0) | 278 (215) | 51/0/0/0 |
| CC | 0.211 | 0.296 | 0.258 | 0.177 | 179.377 | 30/51 | 0.504 | 24 | 41 (0) | 184 (134) | 18/8/4/21 |
| ED | 0.027 | 0.106 | 0.118 | 0.037 | 310.694 | 23/51 | 0.674 | 5 | 15 (0) | 103 (78) | 8/3/12/28 |
| TC | 0.728 | 0.914 | 0.882 | 0.417 | 6.179 | 51/51 | 0.875 | 52 | 7 (0) | 77 (67) | 51/0/0/0 |
| WT | 0.747 | 0.930 | 0.889 | 0.419 | 5.859 | 51/51 | 0.881 | 52 | 4 (0) | 61 (50) | 51/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 9 (specks 0, small 0, islands 9; in tumour 8, touching own GT 1; under NET 7, ET 1, BG 1) · missed 179 (specks 114, small 29, lesions 36; predicted as NET 83, BG 51, ET 37, ED 4, CC 4) · fragmented lesions 1 (+1 pieces)
- **NET**: FP 7 (specks 0, small 0, islands 7; in tumour 2, touching own GT 1; under BG 6, ED 1) · missed 278 (specks 215, small 48, lesions 15; predicted as ET 102, BG 88, NET 50, ED 25, CC 13) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 41 (specks 0, small 0, islands 41; in tumour 39, touching own GT 14; under NET 17, CC 14, ET 5, ED 3, BG 2) · missed 184 (specks 134, small 34, lesions 16; predicted as ET 90, NET 54, BG 25, CC 9, ED 6) · fragmented lesions 3 (+16 pieces)
- **ED**: FP 15 (specks 0, small 0, islands 15; in tumour 15, touching own GT 2; under NET 13, CC 1, ED 1) · missed 103 (specks 78, small 10, lesions 15; predicted as NET 48, BG 31, ET 19, CC 3, ED 2) · fragmented lesions 2 (+2 pieces)
- **TC**: FP 7 (specks 0, small 0, islands 7; in tumour 2, touching own GT 0; under BG 5, ED 2) · missed 77 (specks 67, small 4, lesions 6; predicted as BG 55, NET 13, ED 9) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 4 (specks 0, small 0, islands 4; in tumour 0, touching own GT 0; under BG 4) · missed 61 (specks 50, small 5, lesions 6; predicted as BG 54, NET 6, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00016-000, BraTS-PED-00042-000, BraTS-PED-00052-000, BraTS-PED-00054-000
- NET: BraTS-PED-00003-000, BraTS-PED-00156-000, BraTS-PED-00032-000, BraTS-PED-00094-000, BraTS-PED-00128-000
- CC: BraTS-PED-00003-000, BraTS-PED-00004-000, BraTS-PED-00038-000, BraTS-PED-00042-000, BraTS-PED-00050-000
- ED: BraTS-PED-00003-000, BraTS-PED-00008-000, BraTS-PED-00016-000, BraTS-PED-00045-000, BraTS-PED-00050-000
- TC: BraTS-PED-00156-000, BraTS-PED-00128-000, BraTS-PED-00123-000, BraTS-PED-00255-000, BraTS-PED-00182-000
- WT: BraTS-PED-00156-000, BraTS-PED-00128-000, BraTS-PED-00123-000, BraTS-PED-00255-000, BraTS-PED-00182-000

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
