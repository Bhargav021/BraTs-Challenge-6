# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F0/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

**Checkpoint score 0.471** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.606 · F1 (2026) 0.480 · global Dice 0.547 · global NSD 0.260
**Rare score 0.232** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.472 | 0.539 | 0.483 | 0.268 | 123.359 | 47/52 | 0.718 | 46 | 18 (0) | 102 (57) | 35/8/4/5 |
| NET | 0.656 | 0.874 | 0.777 | 0.364 | 5.718 | 52/52 | 0.781 | 54 | 7 (0) | 176 (152) | 52/0/0/0 |
| CC | 0.111 | 0.186 | 0.203 | 0.141 | 237.029 | 32/52 | 0.566 | 17 | 37 (0) | 196 (148) | 16/11/5/20 |
| ED | 0.076 | 0.147 | 0.082 | 0.039 | 298.416 | 28/52 | 0.361 | 9 | 22 (0) | 93 (66) | 9/11/8/24 |
| TC | 0.780 | 0.946 | 0.850 | 0.366 | 5.094 | 52/52 | 0.851 | 52 | 5 (0) | 67 (63) | 52/0/0/0 |
| WT | 0.783 | 0.942 | 0.885 | 0.384 | 4.067 | 52/52 | 0.881 | 53 | 6 (0) | 51 (46) | 52/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 18 (specks 0, small 0, islands 18; in tumour 17, touching own GT 0; under NET 17, BG 1) · missed 102 (specks 57, small 30, lesions 15; predicted as NET 53, ET 25, BG 24) · fragmented lesions 0 (+0 pieces)
- **NET**: FP 7 (specks 0, small 0, islands 7; in tumour 5, touching own GT 1; under CC 3, BG 2, NET 1, ED 1) · missed 176 (specks 152, small 16, lesions 8; predicted as ET 60, BG 51, NET 44, CC 19, ED 2) · fragmented lesions 1 (+1 pieces)
- **CC**: FP 37 (specks 0, small 0, islands 37; in tumour 28, touching own GT 5; under NET 22, BG 9, CC 2, ED 2, ET 2) · missed 196 (specks 148, small 33, lesions 15; predicted as ET 81, NET 74, BG 26, CC 12, ED 3) · fragmented lesions 5 (+7 pieces)
- **ED**: FP 22 (specks 0, small 0, islands 22; in tumour 15, touching own GT 2; under NET 14, BG 7, ED 1) · missed 93 (specks 66, small 10, lesions 17; predicted as NET 43, BG 37, ET 11, CC 1, ED 1) · fragmented lesions 2 (+2 pieces)
- **TC**: FP 5 (specks 0, small 0, islands 5; in tumour 0, touching own GT 0; under BG 5) · missed 67 (specks 63, small 2, lesions 2; predicted as BG 44, NET 19, ED 3, ET 1) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 6 (specks 0, small 0, islands 6; in tumour 0, touching own GT 0; under BG 6) · missed 51 (specks 46, small 2, lesions 3; predicted as BG 46, NET 5) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00041-000, BraTS-PED-00044-000, BraTS-PED-00072-000, BraTS-PED-00076-000, BraTS-PED-00078-000
- NET: BraTS-PED-00034-000, BraTS-PED-00017-000, BraTS-PED-00167-000, BraTS-PED-00131-000, BraTS-PED-00006-000
- CC: BraTS-PED-00017-000, BraTS-PED-00041-000, BraTS-PED-00047-000, BraTS-PED-00059-000, BraTS-PED-00073-000
- ED: BraTS-PED-00002-000, BraTS-PED-00006-000, BraTS-PED-00017-000, BraTS-PED-00041-000, BraTS-PED-00044-000
- TC: BraTS-PED-00017-000, BraTS-PED-00006-000, BraTS-PED-00162-000, BraTS-PED-00131-000, BraTS-PED-00034-000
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
