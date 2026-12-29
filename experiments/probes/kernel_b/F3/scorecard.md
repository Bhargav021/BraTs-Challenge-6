# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/F3/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

**Checkpoint score 0.517** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.664 · F1 (2026) 0.495 · global Dice 0.582 · global NSD 0.305
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.422 | 0.579 | 0.507 | 0.322 | 114.213 | 31/39 | 0.698 | 25 | 10 (0) | 112 (68) | 22/1/8/8 |
| NET | 0.683 | 0.901 | 0.833 | 0.420 | 5.647 | 39/39 | 0.832 | 42 | 3 (0) | 137 (120) | 39/0/0/0 |
| CC | 0.156 | 0.172 | 0.128 | 0.109 | 262.625 | 23/39 | 0.409 | 7 | 30 (0) | 116 (103) | 13/6/4/16 |
| ED | 0.165 | 0.423 | 0.200 | 0.103 | 222.571 | 14/39 | 0.490 | 6 | 5 (0) | 38 (30) | 7/2/5/25 |
| TC | 0.755 | 0.944 | 0.905 | 0.428 | 4.646 | 39/39 | 0.902 | 41 | 0 (0) | 98 (89) | 39/0/0/0 |
| WT | 0.790 | 0.966 | 0.919 | 0.445 | 3.899 | 39/39 | 0.919 | 41 | 0 (0) | 45 (41) | 39/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 10 (specks 0, small 0, islands 10; in tumour 9, touching own GT 3; under NET 6, ET 3, BG 1) · missed 112 (specks 68, small 23, lesions 21; predicted as NET 75, BG 28, ET 6, CC 2, ED 1) · fragmented lesions 3 (+4 pieces)
- **NET**: FP 3 (specks 0, small 0, islands 3; in tumour 2, touching own GT 0; under CC 2, BG 1) · missed 137 (specks 120, small 13, lesions 4; predicted as BG 59, NET 42, ET 30, CC 5, ED 1) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 30 (specks 0, small 0, islands 30; in tumour 29, touching own GT 9; under NET 17, CC 9, ET 3, BG 1) · missed 116 (specks 103, small 5, lesions 8; predicted as NET 65, ET 22, BG 15, ED 14) · fragmented lesions 2 (+9 pieces)
- **ED**: FP 5 (specks 0, small 0, islands 5; in tumour 5, touching own GT 0; under NET 5) · missed 38 (specks 30, small 4, lesions 4; predicted as BG 13, ET 13, NET 11, ED 1) · fragmented lesions 0 (+0 pieces)
- **TC**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 98 (specks 89, small 4, lesions 5; predicted as BG 66, NET 26, ED 5, ET 1) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 45 (specks 41, small 0, lesions 4; predicted as BG 42, NET 2, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00140-000
- CC: BraTS-PED-00013-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00050-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- TC: BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00133-000, BraTS-PED-00008-000, BraTS-PED-00019-000
- WT: BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00099-000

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
