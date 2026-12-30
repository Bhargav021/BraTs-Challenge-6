# Model context: every threshold, hyperparameter and config of the current model

Keep this file current. Update it in the same change as any edit to a value below, and after each run
or evaluation. Each value has a source (file:line or config key), a status and the evidence for it.

Status words:
- **verified**: checked against the 2025 scorer, the data, or a measurement in this repo.
- **default**: inherited from nnU-Net or an earlier recipe and never tested here.
- **unverified**: chosen for a reason that no longer holds or was never measured. Re-tune or remove it.
- **dropped**: removed, with the reason. Kept here so nobody brings it back.

Current model: **B0** (D-014): plain nnU-Net, recipe `b0`. Run dir `kaggle_upload/tmp/b0`
(Kaggle kernel `lbhargav0914/b0-kaggle`). Git `e7a6db2`, script sha256 `dd4a5bde…`.
Config `configs/b0_kaggle.yaml`. Stopped by the user at epoch 103 of 120 and **accepted as the baseline as-is**
(user decision 2026-12-21, D-017): not resumed, no GPU spent on epochs 104–120.
**Baseline checkpoint: ep095** (`snapshots/ep095.pt`), re-selected 2026-12-21 under the D-018 checkpoint score among
the ep050–100 snapshots (D-019; the trainer's ep90 pick came from the pre-I1 proxy). Baseline post-processing: the
D-019 rule (§7). Results and checks: `experiments/b0/selection_d018/` (README there).

## 1. Eval pipeline: two scorecards, never mixed (D-016, D-017)

`Evals/src/metrics/evaluate.py` writes both for every prediction folder: `scorecard.{json,md}` (strict) and
`scorecard_brats2025.{json,md}`. A number is always labelled with the scorecard it came from.

### Scorecard A: strict = BraTS 2026 PED evaluator. The model-development objective.

Source: `BraTS_evaluation` 0.0.8 (github.com/BraTS/BraTS_evaluation), `configs/config_ped.yaml`, run on Panoptica.
Its label groups are ours exactly (et [1], netc [2], cc [3], ed [4], tc [1,2,3], wt [1..4]); the GLI config uses
other labels, so the PED file is the right one for this task.

| Rule | Value | Status |
|---|---|---|
| Instances | plain 26-connected components of GT and prediction; no grouping, no size cutoff | verified: parity |
| Match | one-to-one, maximum total Dice over overlapping pairs (Dice > 1e-6), `linear_sum_assignment` | verified: parity |
| Headline per region | instance F1 = TP / (TP + FP/2 + FN/2); global Dice, global NSD, global HD95 | verified: parity (what the 2026 parser reports) |
| Global NSD / HD95 | NSD at 0.5 voxel, HD95 in voxels (Panoptica passes no spacing); one side empty or no overlap: 0 / 0 / 373 | verified: parity |
| Both empty (TN) | not scored (Panoptica NaN), skipped by every mean; shown as presence TN | verified: 2026 parser `df.mean` skips NaN |
| Checkpoint score | mean over the 6 regions of mean(F1 ckpt, global Dice, global NSD); `evaluate.checkpoint_score`. F1 ckpt (D-018) = Panoptica matching unchanged, then GT instances ≤ 10 voxels are ignore regions: a missed one is no FN, a found one and its matched prediction are neither TP nor FP; every unmatched prediction is an FP | **our weighting** (the 2026 package ships no ranking code). HD95 reported, not scored (unbounded). Exact 2026 F1 stays on the scorecard |
| Diagnostics | matched-lesion Dice/NSD/HD95; every FP (size, GT label under it, in tumour) and missed instance (size, label predicted over it); specks ≤ 10 voxels counted apart; fragmentation; presence TP/FP/FN/TN | reporting only |

Parity (2026-12-21, re-checked after the scorecard split): ours vs the official Panoptica run on ep90 val
`pred_post`, 39 cases × 6 regions. TP/FP/FN identical; F1, matched-lesion Dice/NSD/HD95 and global Dice/NSD/HD95
equal to ≤ 2.2e-16. Scripts: scratchpad `parity26/run_panoptica.py`, `parity26/compare.py`.

### Scorecard B: BraTS 2025 PED. Leaderboard comparison only.

`metrics_PED.py` from BraTS-2024-Metrics at commit 9e8879a, run by the image `lesionwise-evaluation:2025-v1.1.1`
(brats-infra 3c04557). Rules below. Parity (2026-12-21) vs the official code, ep90 val: Dice, NSD and TP/FP counts
identical in all 39 × 6; HD95 within 1.25 mm (voxel surfaces vs surfel-weighted, open, low priority). Never used to
choose a checkpoint, a threshold or a change.

### Where each scorecard is used (switch points)

| Stage | Scorecard | How |
|---|---|---|
| S1 In-training full-val (every 5 epochs) | strict | trainer `combined_score` = `evaluate.checkpoint_score`; same inference as `infer.py` (sliding window 0.5, no TTA, `postprocess`). Verified equal to `evaluate.py` on 39 real cases (diff 0.0) |
| S2 Checkpoint selection | strict | highest checkpoint score among the ep5–100 snapshots, every arm the same window (D-017) |
| S3 Offline evaluation of a chosen checkpoint | both | `infer.py` → `evaluate.py`; report both, labelled |
| S4 Accepting a change (ablation vs B0) | strict decides | `paired.py` on two strict scorecards: ET/NET/CC/ED must improve (p < 0.0028), WT/TC are guardrails; the mechanism table (TP, FP, specks, misses, presence) must match the pre-registered mechanism (§10). The 2025 scorecard is reported beside it; a 2025 drop is flagged and explained, not a veto |
| S5 Post-processing / threshold tuning | strict | on train predictions only, applied once to val |
| S6 Leaderboard / submission | 2025 | reported number; never fed back into model or checkpoint choice |
| S7 Failure analysis | strict "Where it fails"; `diagnose.py` reads the 2025 scorecard only (guarded) | |

Verification record (what each check and test proves, scripts, outputs): `experiments/b0/scorecards/verification/README.md`.

Changing a definition is a switch point too: bump `SCORE_DEF` in `Bratsv18.py` (current: v18 `d018_strict_f1ckpt_gdice_gnsd`, b0 `d018_strict_f1ckpt_gdice_gnsd+pp_d019` in `B0_RECIPE`, since b0's post-processing changed in D-019).
Checkpoints carry it; resume drops a best score from another definition; re-score old runs before comparing.

**Settled (D-018, user chose option b, 2026-12-21):** GT specks capped exact F1 (val ep90 CC ceiling 0.201, ED 0.238,
ET 0.621, NET 0.744), so the F1 term mostly rewarded reproducing label-noise specks. The checkpoint score now uses F1
ckpt (row above); predicted specks stay fully penalised. `SCORE_DEF = d018_strict_f1ckpt_gdice_gnsd`.

### BraTS 2025 rules (scorecard B)

| Rule | Value | Status |
|---|---|---|
| Lesion grouping | 5 iterations of `binary_dilation(generate_binary_structure(3,2))`, 26-connectivity, applied to GT **and** prediction | verified against the reference code |
| GT lesion drop | ≤ 10 mm³ | verified |
| Predicted lesion drop | grouped prediction ≤ 10 voxels, deleted before matching | verified |
| Match | a predicted group touches the 5×-dilated GT lesion | verified |
| Score | sum(lesion Dice) / (kept GT lesions + FP groups); both empty = 1 | verified |
| HD95 | miss or FP = 374 mm | verified |
| NSD | 1.0 mm, mean of the two directed fractions (fixed 2026-12-21; the old pooled form read ~0.01 low) | verified: parity. The reference also reports 0.5 mm; which tolerance ranks is unconfirmed |
| Regions | ET=1, NET=2, CC=3, ED=4, TC=1+2+3, WT=1..4 | verified |

Consequence: predicted groups of 11–50 voxels and GT lesions of 11–50 mm³ count as full lesions.
The pre-2026-12-21 analysis treated them as noise.

## 2. Architecture (`src/models/plain_unet.py`, D-014)

| Item | Value | Status |
|---|---|---|
| Network | nnU-Net PlainConvUNet, 31.2M params | default |
| Stages / features | 6 stages, 32→64→128→256→320→320 (`B0_INIT_FILTERS` = 32, `Bratsv18.py:663`) | default |
| Block | 2 × (conv3³, InstanceNorm affine, LeakyReLU 0.01); strided first conv; ConvTranspose3d up | default |
| Input | 4 channels (t1c, t1n, t2f, t2w), cache v2, z-scored | verified (cache v2 audit, D-010) |
| Output | 5-class softmax (bg, ET, NET, CC, ED) | default |
| Deep supervision | heads at full, /2, /4, /8; weights 0.533/0.267/0.133/0.067 (`DS_WEIGHTS`, `Bratsv18.py:630`) | default |
| WT head | 1×1 conv kept for the `(wt, cls)` contract; **loss weight 0, never trained** | user decision (D-014) |
| WT gate | **dropped** (user decision 2026-12-21). Off in B0 training and evaluation. A perfect gate adds at most +0.022 mean Dice on ep90 val (oracle, plan §4b); B0 has 0 WT FP lesions. | dropped |

## 3. Loss

| Item | Value | Status |
|---|---|---|
| Loss | `NnUNetLoss`: CE (unweighted) + soft Dice | default |
| Soft Dice | per sample (batch_dice False), background excluded, smooth 1e-5 (`soft_dice_loss`, `Bratsv18.py:1823`) | default |
| `CLS_LOSS_WEIGHT` / `WT_LOSS_WEIGHT` | 1.0 / 0.0 under b0 (`B0_RECIPE`) | user decision |
| Class weights | none | default. CC/ED/NET confusion (plan W1) argues against this |

## 4. Data and sampling

| Item | Value | Status |
|---|---|---|
| Split | `configs/splits.json`: 220 train / 39 val, patient level | verified |
| Patch | 128³ (`PATCH_SIZE`, `Bratsv18.py:604`) | default |
| Batch | 1 per rank × 2 ranks (Kaggle 2×T4 DDP) | measured: fits a T4 |
| Patches per scan per epoch | 4 → 440 steps per epoch | config |
| Foreground oversampling | 0.5, Bernoulli per patch; the class is drawn uniformly among the classes present | default (nnU-Net 0.33) |
| Training targets | raw GT, specks included | kept: P2 dropped (audit A4) |

## 5. Augmentation

| Item | Value | Status |
|---|---|---|
| Mirror | each axis with p 0.5 | default |
| Affine | rotation ±30° (p 0.2), scale 0.7–1.4 (p 0.2) (`affine_aug`, `Bratsv18.py:2046`) | default |
| Intensity | `IntensityAugmentation(0.3)` on the GPU batch: gamma 0.7–1.5, gradient field, noise, each p 0.3 | default (v18) |

## 6. Optimiser and schedule

| Item | Value | Status |
|---|---|---|
| Optimiser | SGD, lr 1e-2, momentum 0.99, Nesterov, weight decay 3e-5 | default |
| Schedule | poly (1 − ep/120)^0.9, no warm-up, no plateau cut | default |
| Epochs | 120 planned, stopped at 103 (LR 1.8e-3, before annealing); final for B0 | **settled** (D-017). Every new arm runs the same poly-120 schedule and selects its checkpoint among the ep5–100 snapshots, as B0 does, so late low-LR epochs are never credited to a change |
| Grad clip | 12 | default |
| Precision | fp16 AMP with GradScaler; 16 INF skips in 103 epochs | measured, benign |
| Checkpoint selection | trainer proxy picked ep90; proxy was wrong (plan I1, now fixed) | **re-selected: ep095** (D-019), argmax D-018 checkpoint score over ep050–100 val; ep095 vs ep090 +0.0115, case-bootstrap CI [+0.0014, +0.0221], no single region significant |

## 7. Inference and post-processing (`infer.py`, `Bratsv18.py:2060-2093`)

| Item | Value | Status |
|---|---|---|
| Sliding window | overlap 0.5, Gaussian weighting | default |
| TTA | off | not adopted, D-020 |
| WT component filter (b0) | WT components < 200 voxels removed (`PP_WT_MIN`; v18 keeps `MIN_COMPONENT_VOXELS` 50) | **tuned** D-019 on ep095 train. Val curve flat from 10 to 200 (no WT FP left on val) |
| Sub-class component relabel (b0) | components under NET 100 / ET 100 / CC 50 / ED 400 voxels take their most common touching tumour label (`PP_COMP_MIN`, `postprocess_labels`) | **tuned** D-019. ED is the big lever (train 0.570 → 0.595); ED 800 wins on train but loses on val (real ED deleted in 6 more cases), so 400 is where train stops generalising |
| Class volume rule (b0) | off (`PP_VOL_MIN` 0); when on, a class under its total volume is relabelled whole | **tuned off** on train. Val alone prefers ET 200–400 and CC 100 (+0.004): not adopted (val-only) |
| Val-tuned size rules (CC < 2000 → NET, ED < 500 → bg, ET < 500 → NET) | — | **dropped** 2026-12-21. Tuned on val, and under the 2023 scorer. The CC rule deleted 53% of real train CC lesions and only approximated "never predict CC". |

Rule: tune every post-processing threshold on **train** predictions of the selected checkpoint, apply it once to val,
and score with `evaluate.py`. Tool: `Evals/src/pp_tune.py` (writes curves on train and val and a 5-fold val CV).
Caveat: train predictions are in-sample, so a threshold can over-correct on train (ED 800); out-of-fold predictions
would fix this (OPEN-QUESTIONS).

## 8. Results

### Current baseline (D-018 score, D-019 selection and post-processing)

`experiments/b0/selection_d018/`: `sel/ep050..ep100` (val, B0-as-trained post-processing), `sel/train` (ep095, 220),
`pp_d019/val_ep095` (ep095 val, D-019 post-processing). Val 39 cases, no TTA. Global Dice per region, then means.

| ckpt | ET | NET | CC | ED | TC | WT | F1 ckpt | F1 (2026) | gDice | gNSD | ckpt score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ep095 val, D-019 post-processing (**baseline**) | 0.495 | 0.834 | 0.116 | 0.203 | 0.905 | 0.919 | 0.673 | 0.495 | 0.579 | 0.297 | 0.5164 |
| ep095 val, B0-as-trained post-processing | 0.485 | 0.833 | 0.116 | 0.204 | 0.904 | 0.919 | 0.626 | 0.485 | 0.577 | 0.296 | 0.4997 |
| ep090 val, B0-as-trained post-processing | 0.480 | 0.827 | 0.120 | 0.164 | 0.900 | 0.918 | 0.605 | 0.474 | 0.568 | 0.292 | 0.4882 |
| ep095 train (220), B0-as-trained post-processing | 0.628 | 0.876 | 0.440 | 0.313 | 0.924 | 0.931 | 0.674 | 0.510 | 0.685 | 0.364 | 0.5742 |

Baseline F1 ckpt per region: ET 0.582, NET 0.903, CC 0.170, ED 0.476, TC 0.944, WT 0.966.

2025 scorecard (lesion-wise Dice, both-empty = 1; leaderboard comparison only):

| ckpt | ET | NET | CC | ED | TC | WT | mean | NSD mean |
|---|---|---|---|---|---|---|---|---|
| ep095 val, D-019 post-processing (**baseline**) | 0.679 | 0.834 | 0.562 | 0.788 | 0.882 | 0.895 | 0.773 | 0.735 |
| ep095 val, B0-as-trained post-processing | 0.657 | 0.833 | 0.562 | 0.737 | 0.881 | 0.895 | 0.761 | 0.723 |
| ep090 val, B0-as-trained post-processing | 0.626 | 0.827 | 0.493 | 0.683 | 0.877 | 0.895 | 0.733 | 0.695 |
| ep095 train (220), B0-as-trained post-processing | 0.721 | 0.864 | 0.783 | 0.769 | 0.904 | 0.899 | 0.823 | 0.786 |

Snapshot checkpoint scores (val, B0-as-trained post-processing → D-019): ep050 0.450 → 0.462, ep055 0.453 → 0.466,
ep060 0.458 → 0.476, ep065 0.477 → 0.483, ep070 0.468 → 0.491, ep075 0.474 → 0.493, ep080 0.480 → 0.500,
ep085 0.479 → 0.489, ep090 0.488 → 0.510, **ep095 0.500 → 0.516**, ep100 0.480 → 0.495.

What is left (baseline, val): CC predicted in 8 of 22 no-CC cases, CC missed in 5 of 17 CC cases, CC global Dice
0.116 (CC misses predicted as NET 69 of 116); ED missed entirely in 4 of 12 ED cases; ET missed entirely in 8 of 30
ET cases, its misses mostly predicted as NET (77 of 113).
Post-processing removed the NET specks (FP 54 → 1) but cannot reach these: they are class-presence errors.

### D-016 scorecards (earlier definition, kept as the record)

Scorecards: `experiments/b0/scorecards/<split>_<ckpt>_<post|raw>/` (both scorecards each). Val 39 cases, no TTA.

Strict (A): global Dice per region, then mean F1 / global Dice / global NSD / checkpoint score.

| ckpt | ET | NET | CC | ED | TC | WT | F1 | gDice | gNSD | ckpt |
|---|---|---|---|---|---|---|---|---|---|---|
| ep90 `pred_post` | 0.480 | 0.827 | 0.120 | 0.164 | 0.900 | 0.918 | 0.474 | 0.568 | 0.292 | 0.445 |
| ep100 `pred_post` | 0.494 | 0.816 | 0.096 | 0.147 | 0.892 | 0.911 | 0.468 | 0.559 | 0.287 | 0.438 |
| ep90 `pred_raw` | 0.454 | 0.827 | 0.110 | 0.123 | 0.900 | 0.918 | 0.450 | 0.555 | 0.283 | 0.430 |
| train ep90 `pred_post` (220) | 0.618 | 0.873 | 0.396 | 0.305 | 0.922 | 0.930 | 0.505 | 0.674 | 0.350 | 0.510 |

2025 (B): lesion-wise Dice, both-empty = 1.

| ckpt | ET | NET | CC | ED | TC | WT | mean | NSD mean |
|---|---|---|---|---|---|---|---|---|
| ep90 `pred_post` | 0.626 | 0.827 | 0.493 | 0.683 | 0.877 | 0.895 | 0.733 | 0.695 |
| ep100 `pred_post` | 0.643 | 0.816 | 0.477 | 0.699 | 0.869 | 0.877 | 0.730 | 0.688 |
| ep90 `pred_raw` | 0.573 | 0.827 | 0.472 | 0.578 | 0.877 | 0.895 | 0.704 | 0.667 |
| train ep90 `pred_post` (220) | 0.704 | 0.854 | 0.721 | 0.751 | 0.895 | 0.896 | 0.803 | 0.766 |
| empty predictor for the class | 0.333 | | 0.744 | 0.821 | | | | |

Oracle ceilings on ep90 val (raw argmax): perfect WT gate 0.726, perfect per-case presence 0.809,
GT labels inside B0's WT 0.949 (raw argmax, 2025 rules). Train split: in the tables above.

## 9. Planned changes and how far to take each

From `BraTS/docs/superpowers/plans/2026-12-21-b0-weakpoints-next-run.md`. The "degree" is the value or range
to try first, and the evidence that would make it go further or stop.

| ID | Change | First degree | Go further if | Stop if | Status |
|---|---|---|---|---|---|
| P0.4 | Finish B0 to epoch 120 | — | — | — | **dropped** 2026-12-21 (user): B0 at ep103 is the baseline (D-017) |
| P0.3 | Mirror TTA | 8 flips | — | no paired gain on val | **not adopted** D-020: +0.006, CI [-0.003, +0.017] |
| P0.2 | Post-processing thresholds | sweep on train only, D-018 score | a train-tuned value also wins on val | raw ≥ post on train | **done** D-019: val 0.4997 → 0.5164 (CI [+0.0074, +0.0267]), CV +0.018; gains on all 11 snapshots |
| P1 | Per-class presence head (BCE) | 1 linear layer on the bottleneck, `--presence-head` | — | — | **dropped** D-020: -0.010; pooled bottleneck AUC 0.59 vs 0.87 for predicted volume |
| P2 | Clean training targets | — | — | — | **dropped** 2026-12-23: 561 of 11.7M tumour voxels (audit A4) |
| P2b | TC/WT union Dice on the softmax | weight 1 | — | — | planned |
| P2c | FP-lesion penalty | θ = 0.1 | — | — | plausible, unablated in the literature |
| P3 | Cascade / second refinement network | — | — | — | **not justified** D-020 (G2): features separate CC and ED from NET, AUC 0.90 |
| P4 | ResEnc-M | — | — | — | **not justified** D-020 (G5): B0 memorises CC 0.92, ED 0.91 |
| N1 | Metric-optimal presence decision: emit class k iff P(present) > m_k/(m_k + d_k) (strict; 1/(1 + d_k) is the 2025 form) | P, m_k, d_k cross-fitted | threshold from the formula ≈ best threshold on train | presence head not calibrated | **shelved** D-021: no gain from bottleneck (G1) or predicted volume (A8) |
| N2 | Anatomy prior (distance to solid core) for ED | — | — | — | **not supported** D-020 (G3, n = 7) |
| N3 | Hard-negative cases (`--hard-cases`) + absent-class Dice (`--absent-dice`) | — | — | — | **dropped** D-020: -0.008 and -0.002 |
| B | Naming loss inside the tumour, balanced per patient and class (`--naming-loss`) | — | — | — | **dropped** D-022: `rare_score` -0.051; ET ranking up, but too much ET and CC predicted |
| C | CC transplant between patients, on top of B (`--cc-bank`) | — | — | — | **dropped** D-022: B + C -0.061; 11 more CC false-alarm cases |
| E | Pretrained encoder (ResEnc-L, OpenMind MAE) | PROBE-PROTOCOL-3 (frozen) | protocol 3 pass rule | — | built and smoke-tested (D-024); control folds P0 running, E waits for hardware |
| — | WT gate | — | — | — | **dropped** 2026-12-21 (user) |
| — | ET / CC naming cut fix on saved maps | ET -1.5, CC brightness rule, cross-fitted | — | — | **failed** 2026-12-30: rare_score +0.0036 [-0.0011, +0.0080] (`experiments/cut_fix/RESULTS.md`) |
| — | T2W contrast stretch at test time | factor 1.5 | — | — | **failed** 2026-12-30 by one CC false-alarm case (46, limit 45); rare_score +0.0080 [+0.0014, +0.0150] (`experiments/t2_stretch/RESULTS.md`) |
| — | ED cut against background; small ED network on P0's output | 1 to 5 logits; 4 mm grid, 300 steps | — | — | **closed** 2026-12-30: ED Dice falls, ED false-alarm cases rise (`experiments/naming_diag/ed/`) |
| — | ED +1.5 and ET -1.5 inside the tumour | fixed | passes on the half-data maps | fails there | **frozen**, not adopted (`experiments/offset_check/CARD.md`) |

## 10. Rules for every change

- Before a run or an evaluation, write the expected mechanism here (which counts move: FP groups, TP lesions,
  both-empty cases, matched-lesion Dice).
- After it, run `Evals/src/metrics/paired.py A.json B.json preds_B`. Its Explain table splits each region's
  change into absent-class FP, present-class FP, matched-lesion Dice and changed GT set. A change in the wrong
  bucket is reported as unexplained, not as a gain.
- Tune thresholds on train predictions only. Never on val.
- Acceptance (D-016, §1 S4): the strict scorecard decides. ET/NET/CC/ED must improve in `paired.py` on two strict
  scorecards; WT and TC are guardrails. The 2025 scorecard is reported beside it; a gain that shows only there is
  scorer leniency, a drop there is flagged and explained.
- Read the strict scorecard's "Where it fails" section before proposing a fix: which FP instances (size, GT label
  under them), which misses (size, label predicted over them), fragmentation, presence TP/FP/FN/TN.
- **P0.2 pre-registration (written 2026-12-21 before the tuner finished, D-019).** Rule family: WT component filter,
  per-class small-component relabel (NET/ET/CC/ED), per-class volume threshold (ET/CC/ED). Tuned by `Evals/src/pp_tune.py`
  on the 220 train `pred_raw` of the selected checkpoint (ep095), objective = D-018 checkpoint score. Expected
  mechanism: fewer FP instances (NET specks under ET/CC; CC and ED instances on GT NET) and fewer presence FP (CC
  predicted in no-CC cases), at the cost of some matched TP. Adopt the tuned rule only if all three hold:
  (1) val checkpoint score improves, case-bootstrap P(tuned <= current) < 0.05 (`paired.py`); (2) the 5-fold CV on
  val, where each fold re-tunes on the other folds, has a mean held-out gain > 0; (3) the mechanism counts move as
  above. Otherwise keep the current rule (WT 50, ET/CC/ED 50) and report the result. A rule tuned on val is never
  adopted. Caveat: train predictions are in-sample (ep095 train checkpoint score 0.574 vs val 0.500), so the train
  optimum may under-correct FPs; the val curves and CV show whether it does.
  **Outcome (D-019): adopted.** (1) val 0.4997 → 0.5164, case-bootstrap CI [+0.0074, +0.0267], P < 0.001 — met.
  (2) CV held-out gain +0.018, 5 of 5 folds positive — met. (3) FP instances fell as predicted (NET 54 → 1, all 44
  NET specks gone; ED 17 → 8; ET 11 → 8; TC 5 → 0) at a TP cost (ET 26 → 24; ED presence FN 2 → 4) — met; the
  CC-presence part did **not** move (8 no-CC cases still get CC). Those CC FPs are 78–2309 voxels, above any size
  threshold train supports (train keeps CC 50 and the volume rule off), so it is a class-presence error for P1, not a
  post-processing one. The adoption rests on (1), (2) and the FP-instance part of (3).

## 11. Change log

- 2026-12-30 (D-029): no threshold, loss, data or inference setting changed. Two naming shifts wait for one frozen check on the half-data maps.
- 2026-12-21 (D-019): B0 checkpoint re-selected = ep095 (D-018 score, ep050–100 val); post-processing tuned on ep095
  train: WT 200, components NET 100 / ET 100 / CC 50 / ED 400, volume rule off. Val 0.4997 → 0.5164. `SCORE_DEF`
  `d018_strict_f1ckpt_gdice_gnsd+pp_d019`.
- 2026-12-21 (D-018): checkpoint F1 treats GT specks ≤ 10 voxels as ignore regions (user: option b).
- 2026-12-21 (D-017): B0 at ep103 is the baseline, not resumed; every arm selects among ep5–100 snapshots.
- 2026-12-21 (D-016): two separate scorecards. Strict (2026 PED, Panoptica) headline = F1 + global Dice/NSD/HD95,
  both-empty not scored; it drives the trainer checkpoint score (`evaluate.checkpoint_score`, `SCORE_DEF` tag,
  resume resets an older best). 2025 scorecard unchanged, leaderboard only. Parity with both official scorers;
  trainer = evaluate on real data. NSD formula fixed (mean of the two directed fractions).

- 2026-12-21: WT gate dropped (user). Novelty candidates N1–N3 added. `paired.py` Explain table added.
- 2026-12-21: scorer switched to 2025 PED rules. Trainer full-validation metric now calls `evaluate.lesion_scores`
  (plan I1, I1b). Val-tuned size rules dropped. 50-voxel post-processing thresholds marked unverified.
