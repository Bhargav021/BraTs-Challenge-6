# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `?` (epoch ?) · pred: `pred_post` · gate: ? · tta: ? · scored 39 · failed 0

**Checkpoint score 0.300** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.476 · F1 (2026) 0.397 · global Dice 0.323 · global NSD 0.102
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.266 | 0.281 | 0.284 | 0.186 | 133.893 | 39/39 | 0.464 | 33 | 134 (0) | 104 (63) | 30/9/0/0 |
| NET | 0.592 | 0.760 | 0.448 | 0.130 | 22.824 | 39/39 | 0.451 | 39 | 22 (0) | 140 (120) | 39/0/0/0 |
| CC | 0.063 | 0.070 | 0.063 | 0.051 | 292.740 | 39/39 | 0.296 | 11 | 187 (0) | 112 (102) | 17/22/0/0 |
| ED | 0.036 | 0.067 | 0.052 | 0.018 | 316.597 | 31/39 | 0.344 | 5 | 71 (0) | 39 (30) | 9/19/3/8 |
| TC | 0.706 | 0.837 | 0.532 | 0.112 | 21.578 | 39/39 | 0.532 | 40 | 16 (0) | 99 (88) | 39/0/0/0 |
| WT | 0.718 | 0.841 | 0.559 | 0.111 | 21.289 | 39/39 | 0.553 | 40 | 18 (0) | 46 (40) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 134 (specks 0, small 0, islands 134; in tumour 18, touching own GT 1; under BG 116, NET 17, ET 1) · missed 104 (specks 63, small 22, lesions 19; predicted as NET 59, ET 30, BG 13, ED 2) · fragmented lesions 1 (+1 pieces)
- **NET**: FP 22 (specks 0, small 0, islands 22; in tumour 1, touching own GT 0; under BG 21, ED 1) · missed 140 (specks 120, small 14, lesions 6; predicted as NET 52, ET 39, BG 27, ED 16, CC 6) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 187 (specks 0, small 3, islands 184; in tumour 59, touching own GT 5; under BG 129, NET 50, CC 4, ET 3, ED 1) · missed 112 (specks 102, small 5, lesions 5; predicted as NET 53, ET 27, ED 18, BG 14) · fragmented lesions 4 (+6 pieces)
- **ED**: FP 71 (specks 0, small 0, islands 71; in tumour 30, touching own GT 1; under BG 42, NET 28, CC 1) · missed 39 (specks 30, small 4, lesions 5; predicted as NET 19, ET 10, BG 9, ED 1) · fragmented lesions 1 (+1 pieces)
- **TC**: FP 16 (specks 0, small 0, islands 16; in tumour 1, touching own GT 0; under BG 15, ED 1) · missed 99 (specks 88, small 4, lesions 7; predicted as NET 48, BG 24, ED 17, ET 9, CC 1) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 18 (specks 0, small 0, islands 18; in tumour 0, touching own GT 0; under BG 18) · missed 46 (specks 40, small 0, lesions 6; predicted as BG 20, NET 16, ET 8, CC 1, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00065-000, BraTS-PED-00072-000, BraTS-PED-00117-000, BraTS-PED-00144-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00117-000, BraTS-PED-00051-000, BraTS-PED-00144-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00023-000, BraTS-PED-00035-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00051-000, BraTS-PED-00065-000
- TC: BraTS-PED-00117-000, BraTS-PED-00051-000, BraTS-PED-00116-000, BraTS-PED-00144-000, BraTS-PED-00060-000
- WT: BraTS-PED-00117-000, BraTS-PED-00051-000, BraTS-PED-00116-000, BraTS-PED-00060-000, BraTS-PED-00144-000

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
