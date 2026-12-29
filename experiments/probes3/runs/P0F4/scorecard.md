# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F4/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 51 · failed 0

**Checkpoint score 0.501** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.613 · F1 (2026) 0.446 · global Dice 0.591 · global NSD 0.299
**Rare score 0.283** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.343 | 0.539 | 0.574 | 0.342 | 94.882 | 41/51 | 0.763 | 37 | 10 (0) | 177 (114) | 33/1/7/10 |
| NET | 0.591 | 0.806 | 0.792 | 0.402 | 7.036 | 51/51 | 0.788 | 55 | 5 (0) | 278 (215) | 51/0/0/0 |
| CC | 0.178 | 0.290 | 0.272 | 0.165 | 179.047 | 28/51 | 0.539 | 20 | 34 (0) | 188 (136) | 18/6/4/23 |
| ED | 0.083 | 0.181 | 0.137 | 0.046 | 294.721 | 23/51 | 0.502 | 9 | 19 (0) | 99 (77) | 9/3/11/28 |
| TC | 0.733 | 0.934 | 0.883 | 0.416 | 6.061 | 51/51 | 0.875 | 52 | 4 (0) | 77 (67) | 51/0/0/0 |
| WT | 0.747 | 0.930 | 0.889 | 0.419 | 5.859 | 51/51 | 0.881 | 52 | 4 (0) | 61 (50) | 51/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 10 (specks 0, small 0, islands 10; in tumour 9, touching own GT 3; under NET 6, ET 3, BG 1) · missed 177 (specks 114, small 28, lesions 35; predicted as NET 95, BG 51, ET 23, ED 4, CC 4) · fragmented lesions 3 (+4 pieces)
- **NET**: FP 5 (specks 0, small 0, islands 5; in tumour 1, touching own GT 0; under BG 4, ET 1) · missed 278 (specks 215, small 49, lesions 14; predicted as BG 90, ET 85, NET 68, ED 24, CC 11) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 34 (specks 0, small 1, islands 33; in tumour 32, touching own GT 13; under NET 15, CC 11, ET 5, BG 2, ED 1) · missed 188 (specks 136, small 36, lesions 16; predicted as NET 84, ET 64, BG 25, CC 8, ED 7) · fragmented lesions 5 (+14 pieces)
- **ED**: FP 19 (specks 0, small 0, islands 19; in tumour 17, touching own GT 2; under NET 15, BG 2, CC 1, ED 1) · missed 99 (specks 77, small 10, lesions 12; predicted as NET 47, BG 31, ET 13, CC 6, ED 2) · fragmented lesions 2 (+2 pieces)
- **TC**: FP 4 (specks 0, small 0, islands 4; in tumour 0, touching own GT 0; under BG 4) · missed 77 (specks 67, small 4, lesions 6; predicted as BG 55, NET 12, ED 10) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 4 (specks 0, small 0, islands 4; in tumour 0, touching own GT 0; under BG 4) · missed 61 (specks 50, small 5, lesions 6; predicted as BG 54, NET 6, ED 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00016-000, BraTS-PED-00042-000, BraTS-PED-00054-000, BraTS-PED-00075-000
- NET: BraTS-PED-00003-000, BraTS-PED-00156-000, BraTS-PED-00032-000, BraTS-PED-00018-000, BraTS-PED-00094-000
- CC: BraTS-PED-00003-000, BraTS-PED-00004-000, BraTS-PED-00038-000, BraTS-PED-00042-000, BraTS-PED-00050-000
- ED: BraTS-PED-00003-000, BraTS-PED-00008-000, BraTS-PED-00016-000, BraTS-PED-00045-000, BraTS-PED-00050-000
- TC: BraTS-PED-00156-000, BraTS-PED-00123-000, BraTS-PED-00128-000, BraTS-PED-00255-000, BraTS-PED-00182-000
- WT: BraTS-PED-00156-000, BraTS-PED-00128-000, BraTS-PED-00123-000, BraTS-PED-00255-000, BraTS-PED-00182-000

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
