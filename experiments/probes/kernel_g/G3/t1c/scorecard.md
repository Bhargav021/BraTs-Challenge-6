# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.384** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.508 · F1 (2026) 0.388 · global Dice 0.453 · global NSD 0.192
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.113 | 0.163 | 0.024 | 0.023 | 308.972 | 33/39 | 0.137 | 6 | 4 (0) | 131 (69) | 7/3/23/6 |
| NET | 0.638 | 0.847 | 0.802 | 0.328 | 9.331 | 39/39 | 0.804 | 40 | 6 (0) | 139 (120) | 39/0/0/0 |
| CC | 0.047 | 0.076 | 0.037 | 0.022 | 339.790 | 22/39 | 0.354 | 2 | 13 (0) | 121 (104) | 4/5/13/17 |
| ED | 0.076 | 0.156 | 0.047 | 0.039 | 297.990 | 14/39 | 0.181 | 3 | 9 (0) | 41 (30) | 3/2/9/25 |
| TC | 0.710 | 0.891 | 0.892 | 0.362 | 6.473 | 39/39 | 0.895 | 40 | 6 (0) | 99 (89) | 39/0/0/0 |
| WT | 0.745 | 0.915 | 0.916 | 0.380 | 5.107 | 39/39 | 0.915 | 41 | 7 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 4 (specks 0, small 0, islands 4; in tumour 2, touching own GT 0; under BG 2, NET 2) · missed 131 (specks 69, small 24, lesions 38; predicted as NET 104, BG 23, ET 3, ED 1) · fragmented lesions 0 (+0 pieces)
- **NET**: FP 6 (specks 0, small 0, islands 6; in tumour 1, touching own GT 1; under BG 5, NET 1) · missed 139 (specks 120, small 14, lesions 5; predicted as NET 85, BG 48, ET 4, CC 2) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 13 (specks 0, small 0, islands 13; in tumour 11, touching own GT 5; under CC 5, NET 5, BG 2, ET 1) · missed 121 (specks 104, small 5, lesions 12; predicted as NET 106, BG 13, ED 1, ET 1) · fragmented lesions 1 (+5 pieces)
- **ED**: FP 9 (specks 0, small 0, islands 9; in tumour 8, touching own GT 5; under ED 4, NET 4, BG 1) · missed 41 (specks 30, small 4, lesions 7; predicted as NET 25, BG 16) · fragmented lesions 2 (+5 pieces)
- **TC**: FP 6 (specks 0, small 0, islands 6; in tumour 1, touching own GT 1; under BG 5, NET 1) · missed 99 (specks 89, small 4, lesions 6; predicted as BG 60, NET 38, ED 1) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 7 (specks 0, small 0, islands 7; in tumour 1, touching own GT 1; under BG 6, NET 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 3) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00089-000, BraTS-PED-00029-000
- CC: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00050-000, BraTS-PED-00051-000
- ED: BraTS-PED-00008-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00050-000, BraTS-PED-00065-000
- TC: BraTS-PED-00019-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00008-000, BraTS-PED-00133-000
- WT: BraTS-PED-00140-000, BraTS-PED-00008-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00117-000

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
