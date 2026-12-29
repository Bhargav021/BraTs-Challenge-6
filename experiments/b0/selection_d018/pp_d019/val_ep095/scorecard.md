# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_tuned` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.516** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.673 · F1 (2026) 0.495 · global Dice 0.579 · global NSD 0.297
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.399 | 0.582 | 0.495 | 0.315 | 132.541 | 32/39 | 0.756 | 24 | 8 (0) | 113 (69) | 22/2/8/7 |
| NET | 0.683 | 0.903 | 0.834 | 0.408 | 5.601 | 39/39 | 0.830 | 42 | 1 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.144 | 0.170 | 0.116 | 0.096 | 271.640 | 25/39 | 0.391 | 7 | 31 (0) | 116 (103) | 12/8/5/14 |
| ED | 0.198 | 0.476 | 0.203 | 0.117 | 209.799 | 15/39 | 0.456 | 7 | 8 (0) | 37 (30) | 8/3/4/24 |
| TC | 0.755 | 0.944 | 0.905 | 0.415 | 4.654 | 39/39 | 0.903 | 41 | 0 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.790 | 0.966 | 0.919 | 0.431 | 3.837 | 39/39 | 0.919 | 41 | 0 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 8 (specks 0, small 0, islands 8; in tumour 8, touching own GT 3; under NET 5, ET 3) · missed 113 (specks 69, small 24, lesions 20; predicted as NET 77, BG 32, ET 2, ED 1, CC 1) · fragmented lesions 2 (+3 pieces)
- **NET**: FP 1 (specks 0, small 0, islands 1; in tumour 1, touching own GT 0; under CC 1) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 65, NET 37, ET 21, CC 7, ED 7) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 31 (specks 0, small 1, islands 30; in tumour 31, touching own GT 11; under NET 17, CC 11, ET 3) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 69, ET 20, BG 14, ED 13) · fragmented lesions 2 (+11 pieces)
- **ED**: FP 8 (specks 0, small 0, islands 8; in tumour 8, touching own GT 0; under NET 8) · missed 37 (specks 30, small 4, lesions 3; predicted as BG 14, NET 12, ET 10, ED 1) · fragmented lesions 0 (+0 pieces)
- **TC**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 70, NET 17, ED 11) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 44, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00144-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00133-000, BraTS-PED-00019-000, BraTS-PED-00008-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00117-000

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
