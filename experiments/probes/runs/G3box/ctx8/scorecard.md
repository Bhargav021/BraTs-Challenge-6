# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `?` (epoch ?) · pred: `pred_post` · gate: ? · tta: ? · scored 39 · failed 0

**Checkpoint score 0.261** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.402 · F1 (2026) 0.341 · global Dice 0.281 · global NSD 0.101
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.216 | 0.229 | 0.279 | 0.202 | 145.097 | 39/39 | 0.513 | 28 | 189 (5) | 109 (65) | 30/9/0/0 |
| NET | 0.519 | 0.646 | 0.390 | 0.131 | 28.658 | 39/39 | 0.392 | 40 | 57 (22) | 139 (119) | 39/0/0/0 |
| CC | 0.034 | 0.037 | 0.056 | 0.038 | 317.496 | 37/39 | 0.398 | 6 | 233 (2) | 117 (103) | 17/20/0/2 |
| ED | 0.031 | 0.053 | 0.053 | 0.020 | 325.566 | 37/39 | 0.434 | 5 | 109 (0) | 39 (30) | 12/25/0/2 |
| TC | 0.629 | 0.736 | 0.448 | 0.107 | 28.104 | 39/39 | 0.451 | 40 | 44 (17) | 99 (88) | 39/0/0/0 |
| WT | 0.617 | 0.713 | 0.457 | 0.109 | 27.702 | 39/39 | 0.458 | 40 | 50 (16) | 46 (40) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 189 (specks 5, small 4, islands 180; in tumour 17, touching own GT 1; under BG 172, NET 17) · missed 109 (specks 65, small 23, lesions 21; predicted as NET 70, ET 20, BG 16, ED 3) · fragmented lesions 1 (+2 pieces)
- **NET**: FP 57 (specks 22, small 4, islands 31; in tumour 1, touching own GT 1; under BG 56, NET 1) · missed 139 (specks 119, small 14, lesions 6; predicted as NET 47, ET 38, BG 37, ED 13, CC 4) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 233 (specks 2, small 2, islands 229; in tumour 29, touching own GT 8; under BG 204, NET 21, CC 6, ET 2) · missed 117 (specks 103, small 5, lesions 9; predicted as NET 64, ET 27, ED 14, BG 12) · fragmented lesions 3 (+8 pieces)
- **ED**: FP 109 (specks 0, small 0, islands 109; in tumour 19, touching own GT 1; under BG 90, NET 18, CC 1) · missed 39 (specks 30, small 4, lesions 5; predicted as NET 18, ET 11, BG 10) · fragmented lesions 1 (+1 pieces)
- **TC**: FP 44 (specks 17, small 2, islands 25; in tumour 1, touching own GT 1; under BG 43, NET 1) · missed 99 (specks 88, small 4, lesions 7; predicted as NET 42, BG 36, ED 16, ET 5) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 50 (specks 16, small 2, islands 32; in tumour 2, touching own GT 2; under BG 48, NET 2) · missed 46 (specks 40, small 0, lesions 6; predicted as BG 30, NET 11, ET 4, ED 1) · fragmented lesions 1 (+2 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00072-000, BraTS-PED-00117-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00117-000, BraTS-PED-00051-000, BraTS-PED-00140-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00035-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00029-000, BraTS-PED-00050-000
- TC: BraTS-PED-00117-000, BraTS-PED-00051-000, BraTS-PED-00116-000, BraTS-PED-00060-000, BraTS-PED-00038-000
- WT: BraTS-PED-00117-000, BraTS-PED-00051-000, BraTS-PED-00116-000, BraTS-PED-00140-000, BraTS-PED-00060-000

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
