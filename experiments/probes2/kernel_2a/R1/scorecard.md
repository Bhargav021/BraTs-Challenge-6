# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/R1/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.511** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.660 · F1 (2026) 0.487 · global Dice 0.576 · global NSD 0.298
**Rare score 0.272** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.407 | 0.592 | 0.495 | 0.315 | 133.349 | 32/39 | 0.737 | 24 | 7 (0) | 113 (69) | 21/2/9/7 |
| NET | 0.683 | 0.902 | 0.834 | 0.418 | 5.323 | 39/39 | 0.834 | 42 | 2 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.139 | 0.167 | 0.106 | 0.091 | 275.700 | 26/39 | 0.378 | 7 | 33 (0) | 116 (103) | 12/9/5/13 |
| ED | 0.147 | 0.390 | 0.191 | 0.101 | 232.959 | 15/39 | 0.496 | 6 | 7 (0) | 38 (30) | 6/3/6/24 |
| TC | 0.755 | 0.944 | 0.906 | 0.423 | 4.373 | 39/39 | 0.905 | 41 | 0 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.790 | 0.966 | 0.923 | 0.442 | 3.570 | 39/39 | 0.924 | 41 | 0 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 7 (specks 0, small 0, islands 7; in tumour 7, touching own GT 3; under NET 4, ET 3) · missed 113 (specks 69, small 23, lesions 21; predicted as NET 79, BG 29, ET 3, ED 1, CC 1) · fragmented lesions 2 (+3 pieces)
- **NET**: FP 2 (specks 0, small 0, islands 2; in tumour 2, touching own GT 0; under CC 2) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 52, NET 47, ET 27, CC 8, ED 3) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 33 (specks 0, small 1, islands 32; in tumour 33, touching own GT 7; under NET 22, CC 7, ET 3, BG 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 63, ET 27, BG 15, ED 11) · fragmented lesions 2 (+7 pieces)
- **ED**: FP 7 (specks 0, small 0, islands 7; in tumour 7, touching own GT 1; under NET 6, ED 1) · missed 38 (specks 30, small 4, lesions 4; predicted as BG 13, ET 13, NET 11, ED 1) · fragmented lesions 1 (+1 pieces)
- **TC**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 61, NET 30, ED 7) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 2, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00144-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00019-000, BraTS-PED-00133-000, BraTS-PED-00140-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00117-000, BraTS-PED-00140-000, BraTS-PED-00099-000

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
