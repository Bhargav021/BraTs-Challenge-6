# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep080.pt` (epoch 80) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.480** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.596 · F1 (2026) 0.475 · global Dice 0.558 · global NSD 0.287
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.414 | 0.538 | 0.466 | 0.307 | 116.834 | 34/39 | 0.662 | 29 | 19 (0) | 108 (68) | 26/4/4/5 |
| NET | 0.617 | 0.774 | 0.828 | 0.403 | 5.185 | 39/39 | 0.827 | 42 | 58 (51) | 137 (120) | 39/0/0/0 |
| CC | 0.143 | 0.173 | 0.121 | 0.092 | 271.314 | 25/39 | 0.441 | 7 | 30 (0) | 116 (103) | 12/8/5/14 |
| ED | 0.148 | 0.195 | 0.113 | 0.083 | 260.009 | 25/39 | 0.367 | 8 | 26 (0) | 36 (29) | 10/13/2/14 |
| TC | 0.746 | 0.935 | 0.900 | 0.408 | 4.449 | 39/39 | 0.898 | 41 | 1 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.781 | 0.957 | 0.919 | 0.429 | 3.470 | 39/39 | 0.919 | 41 | 1 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 19 (specks 0, small 0, islands 19; in tumour 18, touching own GT 3; under NET 17, BG 1, ET 1) · missed 108 (specks 68, small 22, lesions 18; predicted as NET 72, BG 29, ET 5, ED 2) · fragmented lesions 3 (+3 pieces)
- **NET**: FP 58 (specks 51, small 4, islands 3; in tumour 52, touching own GT 12; under CC 27, NET 11, ET 10, BG 6, ED 4) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 53, NET 37, ET 28, ED 11, CC 8) · fragmented lesions 8 (+12 pieces)
- **CC**: FP 30 (specks 0, small 2, islands 28; in tumour 29, touching own GT 8; under NET 17, CC 8, ET 4, BG 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 61, ET 26, BG 16, ED 13) · fragmented lesions 2 (+8 pieces)
- **ED**: FP 26 (specks 0, small 0, islands 26; in tumour 25, touching own GT 3; under NET 18, ED 3, CC 3, ET 1, BG 1) · missed 36 (specks 29, small 4, lesions 3; predicted as BG 13, ET 11, NET 10, ED 2) · fragmented lesions 2 (+3 pieces)
- **TC**: FP 1 (specks 0, small 0, islands 1; in tumour 0, touching own GT 0; under BG 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 62, NET 20, ED 15, ET 1) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 1 (specks 0, small 0, islands 1; in tumour 0, touching own GT 0; under BG 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 2, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00035-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00065-000
- TC: BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00019-000, BraTS-PED-00008-000, BraTS-PED-00140-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00140-000

## Conventions

- source: BraTS 2026 PED evaluator BraTS_evaluation 0.0.8 configs/config_ped.yaml (Panoptica)
- regions: config_ped.yaml label groups: et [1], netc [2], cc [3], ed [4], tc [1,2,3], wt [1,2,3,4]
- instances: plain 26-connected components of GT and prediction; no grouping, no size cutoff
- matching: one-to-one, maximum total Dice over overlapping pairs (Dice > 1e-6), linear_sum_assignment
- f1: TP / (TP + FP/2 + FN/2)
- f1_ckpt: F1 with GT instances <= 10 voxels as ignore regions (D-018): a missed GT speck is no FN, a found one and its matched prediction are neither TP nor FP; every unmatched prediction is an FP
- global: whole-region Dice/NSD/HD95; NSD at 0.5 voxel and HD95 in voxels (Panoptica passes no spacing); one side empty or no overlap: 0 / 0 / 373
- both_empty: not scored (Panoptica NaN): skipped by every mean; counted as presence TN
- matched_instances: inst_* = mean Dice/NSD(1 mm)/HD95(pooled) over matched pairs; None when nothing matched
- speck: instance <= 10 voxels, counted separately (n_fp_speck, n_fn_speck)
- checkpoint_score: mean over regions of mean(f1_ckpt, global_dice, global_nsd); our weighting, HD95 not scored
