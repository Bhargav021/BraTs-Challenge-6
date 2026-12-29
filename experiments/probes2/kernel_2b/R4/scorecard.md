# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/R4/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.514** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.666 · F1 (2026) 0.486 · global Dice 0.576 · global NSD 0.300
**Rare score 0.280** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.432 | 0.590 | 0.503 | 0.322 | 124.656 | 31/39 | 0.747 | 24 | 7 (0) | 113 (68) | 22/1/8/8 |
| NET | 0.675 | 0.895 | 0.834 | 0.418 | 5.342 | 39/39 | 0.829 | 42 | 2 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.131 | 0.162 | 0.118 | 0.094 | 271.494 | 25/39 | 0.394 | 7 | 38 (0) | 116 (103) | 13/8/4/14 |
| ED | 0.154 | 0.457 | 0.175 | 0.098 | 234.059 | 15/39 | 0.459 | 6 | 7 (0) | 38 (30) | 6/3/6/24 |
| TC | 0.746 | 0.935 | 0.903 | 0.426 | 4.175 | 39/39 | 0.900 | 41 | 1 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.781 | 0.957 | 0.920 | 0.443 | 3.287 | 39/39 | 0.919 | 41 | 1 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 7 (specks 0, small 0, islands 7; in tumour 7, touching own GT 2; under NET 5, ET 2) · missed 113 (specks 68, small 24, lesions 21; predicted as NET 77, BG 30, ET 4, ED 1, CC 1) · fragmented lesions 1 (+2 pieces)
- **NET**: FP 2 (specks 0, small 0, islands 2; in tumour 2, touching own GT 1; under CC 1, NET 1) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 65, NET 32, ET 23, ED 9, CC 8) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 38 (specks 0, small 0, islands 38; in tumour 38, touching own GT 11; under NET 23, CC 11, ET 3, ED 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 62, ET 25, BG 15, ED 14) · fragmented lesions 2 (+11 pieces)
- **ED**: FP 7 (specks 0, small 0, islands 7; in tumour 7, touching own GT 0; under NET 7) · missed 38 (specks 30, small 4, lesions 4; predicted as NET 13, BG 12, ET 12, ED 1) · fragmented lesions 0 (+0 pieces)
- **TC**: FP 1 (specks 0, small 0, islands 1; in tumour 1, touching own GT 1; under NET 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 70, NET 15, ED 13) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 1 (specks 0, small 0, islands 1; in tumour 1, touching own GT 1; under NET 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 2, ED 1) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00185-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00019-000, BraTS-PED-00133-000, BraTS-PED-00008-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00144-000, BraTS-PED-00099-000, BraTS-PED-00117-000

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
