# v18-12 eval findings (epoch 11, training layout, 2x T4)

Reviewed 2026-12-17. This file is the reference point for comparing later evals: it records
what was evaluated, the numbers, the paired tests against earlier checkpoints, and how to
read them. Every score below comes from `src/metrics/evaluate.py` (directly or through
`score_case`). Rows marked "variant" are post-processing experiments run on CPU after the
fact; they are not what the checkpoint produced.

## 1. What was evaluated

| Item | Value |
|---|---|
| Checkpoint | `results/v18-12/resume_checkpoint_v18.pt`, epoch 11 (last logged epoch of 15 planned; `status_v18.json` still says "running", last updated 2026-12-13 05:13 UTC; no best checkpoint was saved) |
| Script | `codebase/Bratsv18.py`, sha256 5bcc43b8... (same as the epoch-8 run `v18_l4_calib_r2`) |
| Data | Kaggle `lbhargav0914/brats-ped-val-trainlayout`: the 39 val `.pt` files copied byte for byte from `InputScans_Final` (training layout). Labels checked identical to the local CPU run, 39/39. |
| Split | `splits_v18.json`, 39 val cases (same split as epoch 8, so results pair case for case) |
| Inference | Sliding window from `Bratsv18.py`, no TTA. GPU0 WT-gated, GPU1 ungated (`--no-gate`). Scored on `pred_post` (WT components < 50 voxels removed). |
| Spacing | Not stored in the cache; 1 mm isotropic assumed (affects NSD and the 50 mm3 cut). |
| Run health | Kernel 23.6 min wall. 39/39 ok in both arms, no errors. 20-44 s per case (mean 27 s); slowest 00212. |

## 2. Scorecard (lesion-wise, mean over 39 cases)

Kept GT lesions = GT lesions larger than 50 mm3. "Empty-GT FP" = cases with no GT for the
class where the model still predicted it.

| Region | Dice gated | NSD gated | Dice ungated | Kept GT lesions | TP | FN | FP gated | FP ungated | Empty-GT FP gated / ungated |
|---|---|---|---|---|---|---|---|---|---|
| ET | 0.249 | 0.209 | 0.230 | 26 | 21 | 5 | 67 | 81 | 8 / 8 |
| NET | 0.544 | 0.420 | 0.544 | 41 | 40 | 1 | 47 | 52 | 0 / 0 |
| CC | 0.487 | 0.487 | 0.103 | 9 | 3 | 6 | 160 | 208 | 7 / 19 |
| ED | 0.709 | 0.705 | 0.674 | 9 | 6 | 3 | 25 | 53 | 5 / 5 |
| TC | 0.603 | 0.449 | 0.568 | 42 | 40 | 2 | 36 | 42 | 0 / 0 |
| WT | 0.638 | 0.471 | 0.582 | 42 | 40 | 2 | 26 | 36 | 0 / 0 |

CC and ED rest on 9 kept GT lesions each, so any per-lesion statement about them is fragile.

## 3. Paired tests

Tool: `python -I src/metrics/paired.py A.json B.json <pred_dir_B>` (per-case B minus A,
bootstrap 95% CI, sign-flip permutation p, 10k draws, seed 0). Twelve tests per call, so
treat p < 0.004 (Bonferroni) as the bar for "real".

### 3a. Epoch 8 (A, `Evals/eval_trainlayout/`) vs epoch 11 (B), both gated

| Metric | Region | Epoch 8 | Epoch 11 | Diff [95% CI] | p |
|---|---|---|---|---|---|
| Dice | WT | 0.624 | 0.638 | +0.014 [-0.068, +0.097] | 0.74 |
| Dice | TC | 0.614 | 0.603 | -0.011 [-0.091, +0.070] | 0.79 |
| Dice | NET | 0.570 | 0.544 | -0.025 [-0.104, +0.052] | 0.52 |
| Dice | ET | 0.385 | 0.249 | -0.136 [-0.340, +0.060] | 0.20 |
| Dice | CC | 0.769 | 0.487 | -0.282 [-0.436, -0.154] | 0.0008 |
| Dice | ED | 0.821 | 0.709 | -0.112 [-0.227, -0.013] | 0.064 |
| NSD | WT | 0.393 | 0.471 | +0.079 [+0.014, +0.145] | 0.025 |
| NSD | TC | 0.387 | 0.449 | +0.062 [-0.005, +0.128] | 0.078 |
| NSD | NET | 0.361 | 0.420 | +0.059 [-0.003, +0.124] | 0.077 |

How to read this: the ET/CC/ED drops are not the model getting worse at those classes. At
epoch 8 the model never predicted ET, CC or ED (TP 0), so it collected a score of 1.0 in
every case where the class is absent. At epoch 11 it predicts them, finds real lesions
(ET TP 0 -> 21 of 26, ED 0 -> 6 of 9), and also predicts them in cases where they are absent,
which costs the empty-case credit. ET Dice over GT-present cases rose 0.200 -> 0.290 and ED
0.417 -> 0.470. CC is the exception: it got genuinely worse (section 4). WT boundaries
improved (NSD +0.079), WT overlap did not change significantly.

### 3b. Gate effect: ungated (A) vs WT-gated (B), same epoch-11 checkpoint

| Metric | Region | Ungated | Gated | Diff [95% CI] | p |
|---|---|---|---|---|---|
| Dice | WT | 0.582 | 0.638 | +0.056 [+0.020, +0.099] | 0.0023 |
| Dice | TC | 0.568 | 0.603 | +0.035 [-0.003, +0.078] | 0.10 |
| Dice | CC | 0.103 | 0.487 | +0.384 [+0.230, +0.538] | 0.0002 |
| Dice | ET | 0.230 | 0.249 | +0.019 [+0.000, +0.044] | 0.085 |
| Dice | ED | 0.674 | 0.709 | +0.034 [-0.000, +0.094] | 0.19 |
| Dice | NET | 0.544 | 0.544 | -0.000 [-0.032, +0.027] | 0.99 |
| NSD | WT | 0.400 | 0.471 | +0.072 [+0.044, +0.103] | < 0.0001 |
| NSD | TC | 0.389 | 0.449 | +0.060 [+0.032, +0.091] | 0.0002 |
| NSD | NET | 0.391 | 0.420 | +0.029 [+0.006, +0.049] | 0.014 |

The gate hurt no region (NET Dice is unchanged, -0.0002), and WT Dice, WT NSD, TC NSD and CC
pass the Bonferroni bar.
The mechanism is false-positive suppression: FP lesions drop in every region (WT 36 -> 26,
ED 53 -> 25, CC 208 -> 160) and CC empty-case false alarms drop 19 -> 7. This is the first
real evidence for novelty claim (a) ("WT-gated dual head as a false-positive suppressor",
`docs/OPEN-QUESTIONS.md`, "Which novelty claim do we prove?"). Limits: it is an inference-time ablation of a model
trained with the gate, so it shows the gate helps this model, not that a gated design beats
a single-head model trained on the same budget. That needs one baseline run.

## 4. Where the voxels go (gated, `pred_raw`, all 39 cases)

| GT class (voxels) | -> BG | -> ET | -> NET | -> CC | -> ED |
|---|---|---|---|---|---|
| ET (174k) | 0.15 | **0.57** | 0.28 | 0.00 | 0.00 |
| NET (1.59M) | 0.21 | 0.04 | **0.73** | 0.00 | 0.02 |
| CC (55k) | 0.14 | 0.43 | 0.41 | **0.00** | 0.01 |
| ED (209k) | 0.18 | 0.05 | 0.52 | 0.00 | **0.24** |

Highest predicted probability anywhere (max over cases): ET 0.983, CC 0.403, ED 0.609.
Epoch 8 was ET 0.175, CC 0.152, ED 0.139.

- ET is being learned: 57% of ET voxels are labelled ET (0% at epoch 8; voxel counts from
  `pred_raw` via `src/metrics/paired.py`).
- ED is starting: 24% of ED voxels, the rest mostly called NET.
- CC is not learned at all: real cyst voxels are called ET or NET. The CC that does appear is
  speckle. FP CC components have median size 1 voxel (90th percentile 5 voxels; 159 of 160
  are under 100 voxels), and even the "matched" CC components have median 3 voxels. These
  are scattered voxels where CC wins the argmax at about 0.3-0.4 probability because the
  other classes split the rest.
- FP component sizes for the other classes (median / 90th percentile, voxels): ET 66 / 3036
  (37 of 67 under 100), NET 124 / 3775, ED 57 / 1310 (15 of 25 under 100). Smallest matched
  component: ET 47, ED 15 voxels.

## 5. Post-processing variants (CPU, no GPU)

All rows are `evaluate.score_case` on the saved gated predictions. Every variant was chosen
after looking at these 39 val cases, so the numbers are optimistic until a variant is
confirmed on cases it was not chosen on (train-split predictions or new data).

Lesion-wise Dice mean, with the FP lesion count in brackets:

| Variant | ET | NET | CC | ED | TC | WT |
|---|---|---|---|---|---|---|
| `pred_raw` (no post-processing) | 0.249 (67) | 0.516 (61) | 0.487 (160) | 0.704 (26) | 0.569 (50) | 0.592 (40) |
| `pred_post` (current: drop WT comps < 50 vox) | 0.249 (67) | 0.544 (47) | 0.487 (160) | 0.709 (25) | 0.603 (36) | 0.638 (26) |
| drop WT comps < 1000 vox | 0.251 (66) | 0.583 (38) | 0.487 (160) | 0.709 (25) | 0.665 (26) | 0.700 (16) |
| drop WT comps < 20% of the largest | 0.251 (63) | 0.641 (28) | 0.487 (160) | 0.709 (24) | 0.724 (18) | 0.760 (8) |
| keep largest WT component only | 0.267 (55) | 0.704 (13) | 0.487 (159) | 0.709 (24) | 0.781 (10) | 0.816 (0) |
| relabel ET/CC/ED comps < 50 vox as NET (on `pred_post`) | 0.307 (38) | 0.547 (64) | 0.744 (3) | 0.742 (14) | 0.603 (36) | 0.638 (26) |
| oracle class inside predicted tumour (ceiling) | 0.496 (78) | 0.575 (95) | 0.706 (107) | 0.800 (48) | 0.598 (67) | 0.638 (26) |
| oracle class + keep largest (ceiling) | 0.536 (64) | 0.741 (61) | 0.706 (106) | 0.800 (46) | 0.776 (41) | 0.816 (0) |

What this says:
- **WT false positives are distant, not boundary noise.** 26 FP WT components in 15 of 39
  cases; 20 of 26 lie more than 60 voxels from the tumour, and their centroids sit low on
  axis 2 (median slice 49 of 155) and spread across axis 0, while true tumours sit
  mid-volume. Likely non-brain structures, since the inputs are not skull-stripped
  (inference from position, not inspected visually).
- **Almost every val case has one dominant tumour.** The 42 kept WT lesions are 39 over
  10,000 mm3 plus three smaller ones: 7,789 mm3 (00117, its only lesion, detected), and
  1,271 mm3 (00023) and 1,186 mm3 (00035), both second lesions next to a large one and both
  missed. 00144 has two large lesions (34,134 and 39,823 mm3). "Keep largest" removes all 26
  WT FPs but costs one true lesion (WT TP 40 -> 39, the second lesion in 00144). It is a strong
  prior for pediatric tumours and deletes real second lesions; "drop components under 20% of
  the largest" keeps TP at 40 and removes 18 of 26 FPs. Confirm on other cases before adopting.
- **Classification, not detection, is the bigger gap for ET/CC/ED.** Giving the model the
  right class inside the tumour it already found lifts ET 0.249 -> 0.496, CC 0.487 -> 0.706,
  ED 0.709 -> 0.800. The WT outline is mostly right (voxel Dice 0.817 mean, 0.884 median,
  proxy only; detected-lesion WT Dice 0.847); the class split inside it is wrong.
- **Per-class speckle removal fixes most rare-class FPs and leaves WT untouched.** Relabelling
  ET/CC/ED components under 50 voxels as NET (50 matches the metric's own 50 mm3 GT cut, so
  the threshold was not tuned) cuts CC FP 160 -> 3, ET 67 -> 38, ED 25 -> 14. Sensitivity:
  10 voxels gives ET 0.277 / CC 0.693 / ED 0.736; 100 voxels gives 0.363 / 0.770 / 0.744.
  The CC gain only removes noise: CC is back to "predict almost nothing", which scores
  about what epoch 8 scored with TP 0. It does not mean CC is learned. Not yet combined with
  "keep largest".
- Lesion detection by size (WT / NET / ET): large lesions are all found; ET lesions of
  50-1000 mm3 2 of 5, 1000-10,000 mm3 14 of 16.

## 6. Training deficits this eval points to

1. **Undertrained.** 11 epochs (about 3.5 h of wall time). On the official metric ET and ED
   went from TP 0 at epoch 8 to 21 of 26 and 6 of 9 at epoch 11. The in-training val Dice
   for ET (training-log proxy, not the official metric) was 0.06 at epoch 8 and still rising
   at epoch 11 (0.21 -> 0.26 over epochs 9-11). Published BraTS-PEDs runs train for 200-1000
   epochs (`docs/literature/2026-12-17-rare-class-and-novelty.md`).
2. **CC is not learned.** 0% voxel recall, and the CC output is speckle. CC is 3% of whole-tumour
   voxels in val and appears in 17 of 39 cases (9 kept lesions). Needs a targeted fix
   (class-aware sampling or loss weight), not just more epochs, though more epochs comes first.
3. **ED is confused with NET** (52% of ED voxels called NET). In BraTS, ED is the T2-FLAIR hyperintense region; the
   8-bit per-slice CLAHE inputs flatten that contrast (hypothesis, see the preprocessing item
   in `docs/OPEN-QUESTIONS.md`).
4. **False positives in cases where a class is absent** (ET 8, CC 7, ED 5 cases). The
   official metric punishes these hard (Dice 0 for that case). Per-class presence filtering
   or minimum component size is a free fix at inference (section 5).
5. **Checkpoint bookkeeping is broken.** The per-epoch `combined_score` rose 0.119 -> 0.293
   over epochs 1-11, yet the checkpoint's `best_combined_score` and the status file's
   `best_score` stayed 0.0, so no best checkpoint was ever saved, and the status file still says "running". Checkpoint
   selection should move offline to `src/metrics/evaluate.py` (open question 2026-12-17).
6. **Small lesions.** ET lesions under 1000 mm3 detected 40%; CC and ED 0%, but on very few
   lesions.

## 7. Caveats on the auto-generated `eval/diagnosis.md`

- S07:ED says "ED never committed" from mean probability 0.144 inside GT, but 24% of ED voxels
  are predicted ED and 6 of 9 lesions are found. The rule reads only the mean probability.
- S05:CC and S05:ED ("small lesions mostly missed", rate 0.00) rest on a handful of lesions.
- L01 ("run died") and L06 come from `status_v18.json` and `metrics_v18.jsonl`; there is no
  train.log for this run, so they cannot be cross-checked.
- S00 (class never detected) correctly did not fire: every class has TP > 0.

## 8. Baseline for the next eval

Compare the next checkpoint against this one with:

    python -I src/metrics/paired.py Evals/v18-12/eval_out/eval/scorecard.json <new>/scorecard.json <new>/preds

Check, in order: run health (39/39, training-layout data); TP/FN/FP per class before any
Dice mean; the gated vs ungated pair; CC voxel recall (currently 0.00) and CC FP component
size (currently speckle); ED -> NET confusion (currently 52%); empty-GT FP counts.

Reference targets from published 2025 BraTS-PEDs work (self-reported lesion-wise Dice, not the
official leaderboard; from `docs/literature/2026-12-17-rare-class-and-novelty.md`): ET about
0.69-0.73, NET 0.84-0.90, CC 0.59-0.74, ED 0.83-0.89, TC 0.90-0.93, WT 0.90-0.93. Epoch 11
is at ET 0.249, NET 0.544, CC 0.487 (no CC learned), ED 0.709, TC 0.603, WT 0.638.
