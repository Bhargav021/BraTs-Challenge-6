# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/F8/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.488** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.613 · F1 (2026) 0.472 · global Dice 0.567 · global NSD 0.283
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.398 | 0.547 | 0.505 | 0.316 | 122.203 | 32/39 | 0.740 | 26 | 11 (0) | 111 (69) | 25/2/5/7 |
| NET | 0.664 | 0.877 | 0.826 | 0.399 | 5.652 | 39/39 | 0.825 | 41 | 4 (0) | 138 (120) | 39/0/0/0 |
| CC | 0.150 | 0.178 | 0.111 | 0.097 | 267.804 | 24/39 | 0.371 | 7 | 29 (0) | 116 (103) | 12/7/5/15 |
| ED | 0.097 | 0.204 | 0.136 | 0.061 | 275.522 | 18/39 | 0.465 | 6 | 12 (0) | 38 (29) | 7/6/5/21 |
| TC | 0.741 | 0.917 | 0.903 | 0.406 | 4.525 | 39/39 | 0.904 | 40 | 3 (0) | 99 (89) | 39/0/0/0 |
| WT | 0.781 | 0.957 | 0.918 | 0.422 | 3.480 | 39/39 | 0.914 | 41 | 1 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 11 (specks 0, small 0, islands 11; in tumour 11, touching own GT 1; under NET 10, ET 1) · missed 111 (specks 69, small 24, lesions 18; predicted as NET 76, BG 28, ET 5, ED 1, CC 1) · fragmented lesions 1 (+1 pieces)
- **NET**: FP 4 (specks 0, small 0, islands 4; in tumour 4, touching own GT 1; under ED 2, CC 1, NET 1) · missed 138 (specks 120, small 13, lesions 5; predicted as BG 57, NET 44, ET 31, CC 5, ED 1) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 29 (specks 0, small 0, islands 29; in tumour 28, touching own GT 11; under NET 14, CC 11, ET 3, BG 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 67, ET 23, ED 13, BG 13) · fragmented lesions 2 (+11 pieces)
- **ED**: FP 12 (specks 0, small 0, islands 12; in tumour 12, touching own GT 2; under NET 10, ED 2) · missed 38 (specks 29, small 4, lesions 5; predicted as BG 13, ET 13, NET 12) · fragmented lesions 1 (+2 pieces)
- **TC**: FP 3 (specks 0, small 0, islands 3; in tumour 3, touching own GT 1; under ED 2, NET 1) · missed 99 (specks 89, small 4, lesions 6; predicted as BG 64, NET 29, ED 5, ET 1) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 1 (specks 0, small 0, islands 1; in tumour 1, touching own GT 1; under NET 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 3) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00035-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- TC: BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00133-000, BraTS-PED-00140-000
- WT: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00008-000, BraTS-PED-00117-000, BraTS-PED-00140-000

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
