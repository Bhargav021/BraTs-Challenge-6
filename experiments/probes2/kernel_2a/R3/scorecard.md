# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/R3/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.469** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.609 · F1 (2026) 0.465 · global Dice 0.549 · global NSD 0.249
**Rare score 0.214** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.368 | 0.494 | 0.424 | 0.234 | 149.662 | 36/39 | 0.704 | 23 | 18 (0) | 114 (68) | 24/6/6/3 |
| NET | 0.675 | 0.888 | 0.811 | 0.361 | 5.297 | 39/39 | 0.807 | 42 | 4 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.131 | 0.135 | 0.105 | 0.056 | 272.693 | 36/39 | 0.351 | 14 | 81 (0) | 109 (99) | 16/19/1/3 |
| ED | 0.093 | 0.264 | 0.140 | 0.074 | 263.849 | 16/39 | 0.463 | 5 | 8 (0) | 39 (30) | 5/4/7/23 |
| TC | 0.746 | 0.926 | 0.900 | 0.375 | 5.553 | 39/39 | 0.901 | 41 | 2 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.777 | 0.949 | 0.916 | 0.394 | 4.732 | 39/39 | 0.918 | 41 | 2 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 18 (specks 0, small 0, islands 18; in tumour 17, touching own GT 0; under NET 17, BG 1) · missed 114 (specks 68, small 24, lesions 22; predicted as NET 68, BG 29, ET 13, CC 3, ED 1) · fragmented lesions 0 (+0 pieces)
- **NET**: FP 4 (specks 0, small 0, islands 4; in tumour 4, touching own GT 0; under CC 3, ED 1) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 58, NET 37, ET 29, CC 10, ED 3) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 81 (specks 0, small 1, islands 80; in tumour 75, touching own GT 7; under NET 58, BG 7, ET 6, CC 5, ED 5) · missed 109 (specks 99, small 4, lesions 6; predicted as NET 56, ET 29, BG 14, ED 8, CC 2) · fragmented lesions 2 (+7 pieces)
- **ED**: FP 8 (specks 0, small 0, islands 8; in tumour 7, touching own GT 2; under NET 6, BG 1, ED 1) · missed 39 (specks 30, small 4, lesions 5; predicted as NET 13, BG 13, ET 11, ED 1, CC 1) · fragmented lesions 2 (+2 pieces)
- **TC**: FP 2 (specks 0, small 0, islands 2; in tumour 1, touching own GT 0; under ED 1, BG 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 66, NET 24, ED 8) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 2 (specks 0, small 0, islands 2; in tumour 0, touching own GT 0; under BG 2) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 2, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00072-000, BraTS-PED-00078-000
- NET: BraTS-PED-00019-000, BraTS-PED-00140-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00133-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00023-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- TC: BraTS-PED-00019-000, BraTS-PED-00133-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00117-000
- WT: BraTS-PED-00117-000, BraTS-PED-00008-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00099-000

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
