# Scorecard: strict (BraTS 2026 PED, Panoptica) — model-development objective

ckpt: `/kaggle/working/P0F0/snapshots/ep006.pt` (epoch 6) · pred: `pred_post` · gate: none · tta: False · scored 2 · failed 0

**Checkpoint score 0.141** = mean over regions of mean(F1 ckpt, global Dice, global NSD) · F1 ckpt 0.150 · F1 (2026) 0.142 · global Dice 0.227 · global NSD 0.046
**Rare score 0.000** = the same mean over ET, CC and ED only (D-020).
Both-empty cases are not scored (Panoptica NaN); they appear only as presence TN. F1 ckpt treats GT specks as ignore regions (D-018); F1 (2026) is the exact Panoptica value.

| Region | F1 (2026) | F1 ckpt | global Dice | global NSD | global HD95 | scored cases | matched-lesion Dice | TP | FP (specks) | FN (specks) | presence TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.000 | 0.000 | 0.000 | 0.000 | 373.000 | 1/2 | – | 0 | 0 (0) | 1 (0) | 0/0/1/1 |
| NET | 0.236 | 0.250 | 0.341 | 0.070 | 66.703 | 2/2 | 0.416 | 2 | 12 (0) | 1 (1) | 2/0/0/0 |
| CC | – | – | – | – | – | 0/2 | – | 0 | 0 (0) | 0 (0) | 0/0/0/2 |
| ED | 0.000 | 0.000 | 0.000 | 0.000 | 373.000 | 1/2 | – | 0 | 0 (0) | 2 (1) | 0/0/1/1 |
| TC | 0.236 | 0.250 | 0.398 | 0.080 | 67.248 | 2/2 | 0.478 | 2 | 12 (0) | 1 (1) | 2/0/0/0 |
| WT | 0.236 | 0.250 | 0.398 | 0.080 | 67.248 | 2/2 | 0.478 | 2 | 12 (0) | 1 (1) | 2/0/0/0 |

## Where it fails

FP = predicted instance with no GT match; speck = ≤ 10 voxels, small = 11–50, island = > 50.
"under" = GT label under most of the FP; a missed lesion's "predicted as" = predicted label over most of it.

- **ET**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 1 (specks 0, small 0, lesions 1; predicted as NET 1) · fragmented lesions 0 (+0 pieces)
- **NET**: FP 12 (specks 0, small 0, islands 12; in tumour 0, touching own GT 0; under BG 12) · missed 1 (specks 1, small 0, lesions 0; predicted as BG 1) · fragmented lesions 0 (+0 pieces)
- **CC**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 0 (specks 0, small 0, lesions 0; predicted as –) · fragmented lesions 0 (+0 pieces)
- **ED**: FP 0 (specks 0, small 0, islands 0; in tumour 0, touching own GT 0; under –) · missed 2 (specks 1, small 1, lesions 0; predicted as BG 2) · fragmented lesions 0 (+0 pieces)
- **TC**: FP 12 (specks 0, small 0, islands 12; in tumour 0, touching own GT 0; under BG 12) · missed 1 (specks 1, small 0, lesions 0; predicted as BG 1) · fragmented lesions 0 (+0 pieces)
- **WT**: FP 12 (specks 0, small 0, islands 12; in tumour 0, touching own GT 0; under BG 12) · missed 1 (specks 1, small 0, lesions 0; predicted as BG 1) · fragmented lesions 0 (+0 pieces)

## Worst 5 scored cases per region (by global Dice)

- ET: BraTS-PED-00002-000
- NET: BraTS-PED-00006-000, BraTS-PED-00002-000
- CC: –
- ED: BraTS-PED-00002-000
- TC: BraTS-PED-00006-000, BraTS-PED-00002-000
- WT: BraTS-PED-00006-000, BraTS-PED-00002-000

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
