# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F2/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.483** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.612 · F1 (2026) 0.486 · global Dice 0.566 · global NSD 0.271
**Rare score 0.264** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.448 | 0.554 | 0.459 | 0.239 | 106.321 | 44/52 | 0.625 | 34 | 27 (0) | 107 (68) | 34/7/3/8 |
| NET | 0.674 | 0.833 | 0.789 | 0.389 | 8.315 | 52/52 | 0.796 | 52 | 11 (0) | 363 (328) | 52/0/0/0 |
| CC | 0.223 | 0.316 | 0.251 | 0.152 | 210.387 | 29/52 | 0.594 | 19 | 35 (0) | 161 (116) | 16/10/3/23 |
| ED | 0.079 | 0.201 | 0.154 | 0.053 | 249.326 | 20/52 | 0.430 | 8 | 12 (0) | 117 (86) | 10/1/9/32 |
| TC | 0.721 | 0.880 | 0.860 | 0.391 | 7.425 | 52/52 | 0.868 | 52 | 9 (0) | 159 (139) | 52/0/0/0 |
| WT | 0.769 | 0.888 | 0.884 | 0.403 | 7.347 | 52/52 | 0.893 | 52 | 11 (0) | 63 (46) | 52/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 27 (specks 0, small 0, islands 27; in tumour 24, touching own GT 4; under NET 20, ET 4, BG 3) · missed 107 (specks 68, small 24, lesions 15; predicted as NET 49, BG 43, ET 8, ED 4, CC 3) · fragmented lesions 3 (+4 pieces)
- **NET**: FP 11 (specks 0, small 0, islands 11; in tumour 1, touching own GT 1; under BG 10, ED 1) · missed 363 (specks 328, small 28, lesions 7; predicted as NET 121, BG 96, CC 83, ET 51, ED 12) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 35 (specks 0, small 0, islands 35; in tumour 31, touching own GT 2; under NET 27, BG 4, CC 2, ET 1, ED 1) · missed 161 (specks 116, small 35, lesions 10; predicted as NET 100, ET 29, CC 18, BG 12, ED 2) · fragmented lesions 2 (+2 pieces)
- **ED**: FP 12 (specks 0, small 0, islands 12; in tumour 5, touching own GT 4; under BG 7, ED 4, NET 1) · missed 117 (specks 86, small 9, lesions 22; predicted as NET 67, BG 40, ED 5, ET 3, CC 2) · fragmented lesions 2 (+4 pieces)
- **TC**: FP 9 (specks 0, small 0, islands 9; in tumour 1, touching own GT 1; under BG 8, ED 1) · missed 159 (specks 139, small 15, lesions 5; predicted as BG 104, NET 45, ED 9, ET 1) · fragmented lesions 1 (+1 pieces)
- **WT**: FP 11 (specks 0, small 0, islands 11; in tumour 0, touching own GT 1; under BG 11) · missed 63 (specks 46, small 8, lesions 9; predicted as BG 56, NET 5, ED 2) · fragmented lesions 1 (+1 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00015-000, BraTS-PED-00022-000, BraTS-PED-00046-000, BraTS-PED-00077-000, BraTS-PED-00121-000
- NET: BraTS-PED-00141-000, BraTS-PED-00100-000, BraTS-PED-00097-000, BraTS-PED-00147-000, BraTS-PED-00146-000
- CC: BraTS-PED-00015-000, BraTS-PED-00022-000, BraTS-PED-00043-000, BraTS-PED-00046-000, BraTS-PED-00068-000
- ED: BraTS-PED-00015-000, BraTS-PED-00022-000, BraTS-PED-00026-000, BraTS-PED-00040-000, BraTS-PED-00046-000
- TC: BraTS-PED-00141-000, BraTS-PED-00147-000, BraTS-PED-00015-000, BraTS-PED-00136-000, BraTS-PED-00157-000
- WT: BraTS-PED-00147-000, BraTS-PED-00157-000, BraTS-PED-00136-000, BraTS-PED-00188-000, BraTS-PED-00015-000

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
