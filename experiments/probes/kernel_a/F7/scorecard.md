# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/F7/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.501** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.643 · F1 (2026) 0.475 · global Dice 0.572 · global NSD 0.286
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.383 | 0.555 | 0.481 | 0.304 | 130.029 | 33/39 | 0.720 | 23 | 8 (0) | 114 (69) | 22/3/8/6 |
| NET | 0.670 | 0.893 | 0.819 | 0.396 | 5.421 | 39/39 | 0.809 | 44 | 2 (0) | 135 (119) | 39/0/0/0 |
| CC | 0.138 | 0.183 | 0.145 | 0.110 | 272.331 | 29/39 | 0.491 | 10 | 46 (0) | 113 (103) | 14/12/3/10 |
| ED | 0.147 | 0.355 | 0.177 | 0.090 | 230.836 | 15/39 | 0.450 | 6 | 7 (0) | 38 (30) | 7/3/5/24 |
| TC | 0.738 | 0.926 | 0.896 | 0.399 | 4.572 | 39/39 | 0.893 | 41 | 2 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.773 | 0.949 | 0.916 | 0.418 | 3.734 | 39/39 | 0.914 | 41 | 2 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 8 (specks 0, small 0, islands 8; in tumour 7, touching own GT 1; under NET 6, ET 1, BG 1) · missed 114 (specks 69, small 23, lesions 22; predicted as NET 75, BG 28, ET 8, CC 2, ED 1) · fragmented lesions 1 (+1 pieces)
- **NET**: FP 2 (specks 0, small 0, islands 2; in tumour 1, touching own GT 1; under BG 1, NET 1) · missed 135 (specks 119, small 12, lesions 4; predicted as BG 60, NET 42, ET 20, CC 8, ED 5) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 46 (specks 0, small 1, islands 45; in tumour 43, touching own GT 8; under NET 28, CC 7, ET 6, BG 3, ED 2) · missed 113 (specks 103, small 4, lesions 6; predicted as NET 59, ET 28, BG 15, ED 11) · fragmented lesions 2 (+8 pieces)
- **ED**: FP 7 (specks 0, small 0, islands 7; in tumour 7, touching own GT 0; under NET 7) · missed 38 (specks 30, small 4, lesions 4; predicted as BG 16, ET 10, NET 10, CC 2) · fragmented lesions 0 (+0 pieces)
- **TC**: FP 2 (specks 0, small 0, islands 2; in tumour 1, touching own GT 1; under BG 1, NET 1) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 65, NET 23, ED 9, ET 1) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 2 (specks 0, small 0, islands 2; in tumour 1, touching own GT 1; under BG 1, NET 1) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 45) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00116-000, BraTS-PED-00117-000
- NET: BraTS-PED-00019-000, BraTS-PED-00140-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00089-000
- CC: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00140-000, BraTS-PED-00133-000, BraTS-PED-00019-000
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
