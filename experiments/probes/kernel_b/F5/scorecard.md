# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/F5/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.501** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.639 · F1 (2026) 0.473 · global Dice 0.578 · global NSD 0.288
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.366 | 0.519 | 0.480 | 0.286 | 151.008 | 33/39 | 0.776 | 22 | 10 (0) | 115 (69) | 22/3/8/6 |
| NET | 0.670 | 0.890 | 0.841 | 0.407 | 5.073 | 39/39 | 0.837 | 41 | 2 (0) | 138 (120) | 39/0/0/0 |
| CC | 0.138 | 0.173 | 0.129 | 0.097 | 275.107 | 26/39 | 0.455 | 7 | 28 (0) | 116 (103) | 11/9/6/13 |
| ED | 0.151 | 0.379 | 0.182 | 0.095 | 232.140 | 15/39 | 0.480 | 6 | 6 (0) | 38 (30) | 7/3/5/24 |
| TC | 0.742 | 0.930 | 0.910 | 0.412 | 4.150 | 39/39 | 0.906 | 40 | 1 (0) | 99 (89) | 39/0/0/0 |
| WT | 0.771 | 0.944 | 0.924 | 0.430 | 3.493 | 39/39 | 0.921 | 39 | 1 (0) | 47 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 10 (specks 0, small 0, islands 10; in tumour 10, touching own GT 0; under NET 10) · missed 115 (specks 69, small 24, lesions 22; predicted as NET 78, BG 28, ET 6, ED 3) · fragmented lesions 0 (+0 pieces)
- **NET**: FP 2 (specks 0, small 0, islands 2; in tumour 1, touching own GT 0; under CC 1, BG 1) · missed 138 (specks 120, small 13, lesions 5; predicted as BG 60, NET 47, ET 23, CC 6, ED 2) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 28 (specks 0, small 0, islands 28; in tumour 25, touching own GT 10; under NET 14, CC 10, BG 3, ED 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 66, ET 22, BG 15, ED 13) · fragmented lesions 3 (+10 pieces)
- **ED**: FP 6 (specks 0, small 0, islands 6; in tumour 6, touching own GT 1; under NET 6) · missed 38 (specks 30, small 4, lesions 4; predicted as ET 14, BG 13, NET 11) · fragmented lesions 1 (+1 pieces)
- **TC**: FP 1 (specks 0, small 0, islands 1; in tumour 0, touching own GT 0; under BG 1) · missed 99 (specks 89, small 4, lesions 6; predicted as BG 64, NET 29, ED 6) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 1 (specks 0, small 0, islands 1; in tumour 0, touching own GT 0; under BG 1) · missed 47 (specks 41, small 0, lesions 6; predicted as BG 44, NET 3) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00072-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00035-000, BraTS-PED-00144-000, BraTS-PED-00140-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00019-000, BraTS-PED-00144-000, BraTS-PED-00133-000, BraTS-PED-00008-000, BraTS-PED-00185-000
- WT: BraTS-PED-00008-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00099-000, BraTS-PED-00117-000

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
