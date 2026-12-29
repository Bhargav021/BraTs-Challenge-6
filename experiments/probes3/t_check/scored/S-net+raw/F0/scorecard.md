# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F0/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.476** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.618 · F1 (2026) 0.484 · global Dice 0.549 · global NSD 0.261
**Rare score 0.242** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.477 | 0.545 | 0.483 | 0.264 | 123.277 | 47/52 | 0.715 | 45 | 19 (0) | 103 (57) | 35/8/4/5 |
| NET | 0.657 | 0.876 | 0.779 | 0.364 | 5.681 | 52/52 | 0.782 | 54 | 8 (0) | 176 (152) | 52/0/0/0 |
| CC | 0.122 | 0.199 | 0.209 | 0.142 | 233.318 | 31/52 | 0.561 | 18 | 32 (0) | 195 (148) | 16/10/5/21 |
| ED | 0.086 | 0.202 | 0.088 | 0.047 | 275.431 | 28/52 | 0.355 | 11 | 19 (0) | 91 (66) | 8/11/9/24 |
| TC | 0.780 | 0.946 | 0.852 | 0.367 | 5.067 | 52/52 | 0.853 | 52 | 5 (0) | 67 (63) | 52/0/0/0 |
| WT | 0.783 | 0.942 | 0.885 | 0.384 | 4.067 | 52/52 | 0.881 | 53 | 6 (0) | 51 (46) | 52/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 19 (specks 0, small 0, islands 19; in tumour 18, touching own GT 0; under NET 17, BG 2) · missed 103 (specks 57, small 30, lesions 16; predicted as NET 52, ET 27, BG 24) · fragmented lesions 0 (+0 pieces)
- **NET**: FP 8 (specks 0, small 0, islands 8; in tumour 5, touching own GT 2; under CC 4, BG 3, NET 1) · missed 176 (specks 152, small 16, lesions 8; predicted as ET 60, BG 51, NET 43, CC 20, ED 2) · fragmented lesions 2 (+2 pieces)
- **CC**: FP 32 (specks 0, small 1, islands 31; in tumour 22, touching own GT 5; under NET 18, BG 10, CC 3, ET 1) · missed 195 (specks 148, small 33, lesions 14; predicted as ET 85, NET 73, BG 26, CC 10, ED 1) · fragmented lesions 5 (+7 pieces)
- **ED**: FP 19 (specks 0, small 0, islands 19; in tumour 12, touching own GT 2; under NET 11, BG 7, ED 1) · missed 91 (specks 66, small 10, lesions 15; predicted as NET 41, BG 37, ET 9, CC 3, ED 1) · fragmented lesions 2 (+2 pieces)
- **TC**: FP 5 (specks 0, small 0, islands 5; in tumour 0, touching own GT 0; under BG 5) · missed 67 (specks 63, small 2, lesions 2; predicted as BG 44, NET 19, ED 3, ET 1) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 6 (specks 0, small 0, islands 6; in tumour 0, touching own GT 0; under BG 6) · missed 51 (specks 46, small 2, lesions 3; predicted as BG 46, NET 5) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00041-000, BraTS-PED-00044-000, BraTS-PED-00072-000, BraTS-PED-00076-000, BraTS-PED-00078-000
- NET: BraTS-PED-00034-000, BraTS-PED-00017-000, BraTS-PED-00167-000, BraTS-PED-00131-000, BraTS-PED-00006-000
- CC: BraTS-PED-00017-000, BraTS-PED-00041-000, BraTS-PED-00047-000, BraTS-PED-00059-000, BraTS-PED-00073-000
- ED: BraTS-PED-00002-000, BraTS-PED-00006-000, BraTS-PED-00041-000, BraTS-PED-00044-000, BraTS-PED-00047-000
- TC: BraTS-PED-00017-000, BraTS-PED-00006-000, BraTS-PED-00162-000, BraTS-PED-00034-000, BraTS-PED-00131-000
- WT: BraTS-PED-00162-000, BraTS-PED-00006-000, BraTS-PED-00017-000, BraTS-PED-00102-000, BraTS-PED-00240-000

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
