# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.471** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.608 · F1 (2026) 0.447 · global Dice 0.550 · global NSD 0.254
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.346 | 0.517 | 0.443 | 0.261 | 145.697 | 32/39 | 0.731 | 20 | 8 (0) | 117 (69) | 20/2/10/7 |
| NET | 0.669 | 0.867 | 0.822 | 0.367 | 5.900 | 39/39 | 0.810 | 43 | 7 (0) | 136 (119) | 39/0/0/0 |
| CC | 0.084 | 0.143 | 0.084 | 0.073 | 294.941 | 22/39 | 0.442 | 5 | 22 (0) | 118 (104) | 9/5/8/17 |
| ED | 0.102 | 0.297 | 0.166 | 0.078 | 262.325 | 16/39 | 0.555 | 5 | 7 (0) | 39 (30) | 6/4/6/23 |
| TC | 0.724 | 0.905 | 0.888 | 0.364 | 6.940 | 39/39 | 0.890 | 41 | 5 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.757 | 0.919 | 0.900 | 0.377 | 6.325 | 39/39 | 0.902 | 41 | 6 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 8 (specks 0, small 0, islands 8; in tumour 8, touching own GT 1; under NET 7, ET 1) · missed 117 (specks 69, small 24, lesions 24; predicted as NET 83, BG 32, ED 1, ET 1) · fragmented lesions 1 (+1 pieces)
- **NET**: FP 7 (specks 0, small 0, islands 7; in tumour 4, touching own GT 1; under BG 4, ED 1, CC 1, NET 1) · missed 136 (specks 119, small 13, lesions 4; predicted as BG 73, NET 41, ET 14, CC 6, ED 2) · fragmented lesions 2 (+2 pieces)
- **CC**: FP 22 (specks 0, small 0, islands 22; in tumour 20, touching own GT 7; under NET 9, CC 6, ET 4, BG 3) · missed 118 (specks 104, small 5, lesions 9; predicted as NET 66, ET 21, BG 19, ED 11, CC 1) · fragmented lesions 2 (+7 pieces)
- **ED**: FP 7 (specks 0, small 0, islands 7; in tumour 7, touching own GT 0; under NET 6, ET 1) · missed 39 (specks 30, small 4, lesions 5; predicted as BG 16, NET 13, ET 10) · fragmented lesions 0 (+0 pieces)
- **TC**: FP 5 (specks 0, small 0, islands 5; in tumour 1, touching own GT 1; under BG 4, NET 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 69, NET 24, ED 5) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 6 (specks 0, small 0, islands 6; in tumour 2, touching own GT 2; under BG 4, NET 2) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 45) · fragmented lesions 2 (+2 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00089-000, BraTS-PED-00185-000, BraTS-PED-00029-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00029-000, BraTS-PED-00133-000, BraTS-PED-00099-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00029-000, BraTS-PED-00099-000, BraTS-PED-00112-000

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
