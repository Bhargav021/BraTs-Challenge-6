# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/R6/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.466** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.598 · F1 (2026) 0.454 · global Dice 0.551 · global NSD 0.247
**Rare score 0.215** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.366 | 0.471 | 0.431 | 0.257 | 139.561 | 36/39 | 0.666 | 26 | 21 (0) | 111 (68) | 27/6/3/3 |
| NET | 0.658 | 0.868 | 0.817 | 0.359 | 5.663 | 39/39 | 0.818 | 41 | 5 (0) | 138 (120) | 39/0/0/0 |
| CC | 0.104 | 0.114 | 0.096 | 0.053 | 285.043 | 37/39 | 0.350 | 14 | 78 (0) | 109 (98) | 16/20/1/2 |
| ED | 0.104 | 0.288 | 0.156 | 0.071 | 254.952 | 15/39 | 0.474 | 5 | 9 (0) | 39 (30) | 6/3/6/24 |
| TC | 0.733 | 0.914 | 0.896 | 0.363 | 4.473 | 39/39 | 0.896 | 41 | 4 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.760 | 0.936 | 0.911 | 0.379 | 3.634 | 39/39 | 0.912 | 41 | 4 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 21 (specks 0, small 0, islands 21; in tumour 19, touching own GT 3; under NET 17, ET 2, BG 2) · missed 111 (specks 68, small 24, lesions 19; predicted as NET 70, BG 31, ET 7, CC 2, ED 1) · fragmented lesions 2 (+3 pieces)
- **NET**: FP 5 (specks 0, small 0, islands 5; in tumour 1, touching own GT 1; under BG 4, CC 1) · missed 138 (specks 120, small 14, lesions 4; predicted as BG 60, NET 42, ET 24, CC 8, ED 4) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 78 (specks 0, small 1, islands 77; in tumour 74, touching own GT 5; under NET 62, ET 6, BG 4, CC 3, ED 3) · missed 109 (specks 98, small 4, lesions 7; predicted as NET 54, ET 29, BG 16, ED 9, CC 1) · fragmented lesions 3 (+6 pieces)
- **ED**: FP 9 (specks 0, small 0, islands 9; in tumour 9, touching own GT 2; under NET 8, ED 1) · missed 39 (specks 30, small 4, lesions 5; predicted as NET 14, BG 12, ET 9, CC 3, ED 1) · fragmented lesions 2 (+2 pieces)
- **TC**: FP 4 (specks 0, small 0, islands 4; in tumour 1, touching own GT 0; under BG 3, ED 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 60, NET 29, ED 9) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 4 (specks 0, small 0, islands 4; in tumour 1, touching own GT 1; under BG 3, NET 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 2, ED 1) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00089-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00023-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00185-000, BraTS-PED-00019-000, BraTS-PED-00144-000, BraTS-PED-00133-000, BraTS-PED-00117-000
- WT: BraTS-PED-00185-000, BraTS-PED-00117-000, BraTS-PED-00099-000, BraTS-PED-00008-000, BraTS-PED-00140-000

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
