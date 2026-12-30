# Proposals: where to fix the per-patient naming error of CC and ED

Labels: [M] = measured, with source. [E] = my estimate. "Brief n" = numbered fact in BRIEF.md.
Paths are relative to `BraTs-Challenge-6/`. `Bv18` = `codebase/Bratsv18.py`.

**Words.** Margin: log p(tissue) - log p(NET); above 0 the voxel is named as the tissue. Cut: the margin value where we switch names.
Contrast: median z-scored brightness of the tissue minus that of NET, same patient, one MRI channel.
AUC: chance that a random tissue voxel outranks a random NET voxel (0.5 = coin flip). Recall: share of true tissue voxels named correctly.
OOF: predicted by a network that did not train on that patient. Logit: unit of the margin.

## 0. New checks that changed my view
Source of S1 to S5: `experiments/probes3/t_check/auc/features.npz` (all 259 OOF patients; voxels inside the predicted tumour; at most 3000 per patient and
tissue; patients with at least 50 sampled voxels of both tissue and NET: CC 75, ED 50, ET 165). Exploratory voxel estimates, not challenge scores.
I looked at several quantities without multiplicity correction. Scripts: `/tmp/claude-1000/s/300703410573/scratchpad/chk.py`, `chk2.py`, `chk3.py`, `chk4.py`.
S6 source: `so.json`, read with `so_fit.py` (strict scorer, 259 patients).

- **S1. For CC it is mostly not one offset for the whole patient.** If a patient had a common offset b, the margins in cyst and in NET would move together (slope 1).
  Regression of the patient-median margin in the tissue on that in true NET: CC slope 0.26, R2 0.02; ED slope 1.01, R2 0.26; ET R2 0.00 [M].
  So "shift the cut" is the wrong picture for CC. The margin of the cyst itself varies (SD 6.8 logits), while other tissue is steadier.
- **S2. Missed cysts have half the T2W contrast.** 20 of 75 CC patients have recall under 0.2, 33 have recall over 0.6. Median T2W contrast 0.89 against 1.69.
  Spearman correlation of contrast with the cyst margin 0.43 [0.21, 0.62] [M]. ET shows the same with T1C: 0.10 against 0.58, correlation 0.48 [0.33, 0.60] [M].
  ED is weaker: FLAIR 0.15 against 0.41, correlation 0.29 [0.01, 0.58] [M].
- **S3. In those 20 missed-cyst patients one raw channel ranks better than the network.** Median within-patient AUC: network 0.776, raw T2W alone 0.892 [M].
  In the 33 good patients it is the reverse (0.994 against 0.955) [M]. For ED, T2W alone does not help (0.395 in the missed patients) [M].
  Caveat: the groups are chosen by the network's own failure, which lowers its AUC by selection. The T2W value itself is less affected.
- **S4. Brightness of the scan does not explain the error.** NET brightness in four channels predicts neither the margin nor the best cut (cross-fitted R2 below 0 for CC and ED) [M].
  This argues against "whole-head z-scoring moves the zero point" (`src/data/preprocess.py:88-113`). I therefore propose no new normalisation.
- **S5. A lower cut, used only when the patient's 95th percentile margin is high, is null.** Cross-fitted voxel Dice CC -0.003 [-0.012, +0.004], ED -0.004 [-0.010, +0.001] [M].
  It adds one more closed form to A8, A10 and A11.
- **S5b. Dice value of a patient's own best cut, larger sample than A10** (voxels in the predicted tumour): CC 0.471 to 0.591 (n = 76), ED 0.464 to 0.624 (n = 51) [M].
  This is an oracle, and part of the gain is selection. It agrees with brief 11.
- **S6. The error is fine in space and the margins are steep.** Oracle names per 4-voxel block give +0.112, per 8-voxel block +0.017, exact names +0.299 rare_score.
  The border-band oracle (+0.228) says nothing for or against contour methods: the band holds 78% of all true CC voxels (brief 10). A global CC bias from -1.5 to +2.5 logits moves CC Dice by at most 0.004 [M].

**Reading:** training must teach low-contrast cysts, or the output must use the patient's own raw contrast. ED needs separate expectations: a quarter of its variance is a real offset,
and the rest looks like missing signal (brief 3).

## 1. b0 augmentation against the real nnU-Net default
The nnU-Net column is from memory (v2 trainer); check it against source before building.
| Step | b0 | nnU-Net default | Gap |
|---|---|---|---|
| Rotation, scale | p 0.2 each, 30 degrees, 0.7 to 1.4 (`Bv18:2176`) | same values | no pre-crop: corners become air |
| Mirror | 3 axes (`Bv18:1255`) | same | none |
| Gamma | p 0.3, **one exponent for all channels**, mean and SD not restored (`Bv18:916-927`) | p 0.3 plus p 0.1 inverted, **exponent per channel**, mean and SD restored | channel ratios never vary |
| Contrast | **none** | p 0.15, 0.75 to 1.25, per channel | missing |
| Brightness | **none**; a smooth ramp, same for all channels (`Bv18:928-937`) | p 0.15, 0.75 to 1.25, per channel | missing |
| Noise | p 0.3, SD 0.05 | p 0.1, stronger | weaker |
| Blur; low resolution | **none** | p 0.2; p 0.25, per channel | missing |

A cyst is named from relations between channels (bright T2W, dark T1). b0 never changes one channel against another.
**Against its importance:** the DKFZ nnU-Net model reaches CC 0.211 and ED 0.168 (`docs/literature/2026-12-26-claimable-results.md`, 2b) [M], the same as P0. If it used the default trainer,
which I have not verified, copying the default will not fix CC. That is why idea A goes further than idea B.

## 2. Ideas

### A. Contrast swap inside the label (training)
- (a) New step before `batch_intensity_aug` in `train_batch_aug`, `Bv18:2193`. Uses the training label.
- (b) Brief 2, 5, 6; S1, S2.
- (c) For patient i with tissue c, draw another training patient j who has c. Per channel m: x'_m = x_m + w(v) * (D_jm - D_im), where D is the contrast and w is the label mask blurred by about 1 voxel.
  Cysts are thin (brief 10), so a blurred mask would dilute the edit: rescale w so that the measured contrast change equals the target, and check that on each patch.
  The edit is one shift per tissue, but the output stays voxel by voxel, so the 8-voxel ceiling (brief 9) does not apply.
  Position, shape, volume and texture stay; only contrast changes. The network sees each cyst at many contrasts, so P(cyst | contrast) must lean on shape and relative brightness.
  Unlike the closed cyst transplant (arm C), no cyst is added, so the amount of CC in training does not change. That amount is what drove arm C to over-call.
- (d) [E] CC global Dice +0.03 to +0.06, ET +0.00 to +0.02, ED about 0, rare_score +0.01 to +0.03. CC recall in the low-contrast third rises most. This is below the detectable +0.037.
- (e) **CPU kill test on existing P0 checkpoints: is contrast causal?** One tumour-centred window per run. Raise T2W contrast in the 20 low-recall patients to 1.69; lower it in the 33 high-recall patients to 0.89.
  Two runs each, 53 patients: 106 passes at 25 s, about 45 min. Pass: median recall rises by at least 0.30 in the first group AND falls by at least 0.20 in the second.
  Otherwise contrast is only a marker of something else, and A dies. If it passes: 5 folds, about 19 GPU hours, rare_score lower 95% bound above 0 and CC false-alarm cases at most 48 (P0: 43).
- (f) Strongest objection: a low-contrast cyst may truly look like NET, or the label may be opinion. Then A teaches the network to call NET a cyst, as arms B and C did. S3 speaks against this for T2W, not for ED.
  Second: the network could learn the blurred edge of the edit. Control: apply the same edit with zero contrast change to NET regions.

### B. Independent per-channel contrast, gamma, blur and low resolution (training)
- (a) `IntensityAugmentation`, `Bv18:905-944`.
- (b) Brief 5, 6; the table above.
- (c) Early features are sums over channels, s = sum_m w_m x_m. A shared factor b gives b*s: same direction. Independent factors give sum_m w_m b_m x_m: the direction changes,
  so the network cannot rely on one exact channel ratio.
- (d) [E] rare_score 0 to +0.015; the train-to-new-patient gap in CC AUC (0.981 to 0.859) shrinks by 0.01 to 0.03.
- (e) CPU kill test on P0: scale only T2W contrast by 0.75 and 1.25, then all four channels by the same factors, on 30 CC patients: 5 passes each with the baseline, about 63 min.
  Pass: median absolute change of the cyst margin at least 2 logits for T2W alone, and at least twice the all-channel change. Else the network is already stable, and B dies.
- (f) The DKFZ result above. S4 also says scan-level brightness is not the driver.

### C. Patient-specific relabel from the network's own confident voxels (CPU, post-hoc)
- (a) New step between argmax and `postprocess_labels` (`Bv18:2199`, `postprocess`), in an experiment folder.
- (b) Brief 2; S3.
- (c) In one patient, take confident CC and confident NET voxels as seeds. Fit a small ridge or logistic model on that patient only: four raw channels, their 3-voxel means and the margin.
  Decide voxel by voxel, never by piece or block: perfect piece names give only +0.057, and perfect 8-voxel names +0.017 (brief 9).
  Relabel only voxels with a doubtful margin. Score = margin/T + a * LLR_patient(raw), with T and a cross-fitted over folds.
  **New against closed work:** the T check fitted one model across patients, and A11 used only the margin. Here the raw-to-tissue rule is learned inside the patient, so a low-contrast cyst gets its own rule.
- (d) [E] CC Dice +0.01 to +0.03, rare_score +0.003 to +0.012, ED about 0.
- (e) CPU: OOF maps plus cache, no forward pass, about 1 h in one thread [E]. Pass: cross-fitted rare_score difference at least +0.008 with lower 95% bound above 0 (bootstrap over 259), CC false-alarm cases at most 45.
- (f) It needs seeds. Only 8 of the 20 low-recall CC patients have at least 20 sampled true cyst voxels named as cyst [M]; with none, nothing happens. Seeds in false-alarm patients make those errors grow.

### D. Keep absolute brightness: no InstanceNorm in the first block, raw input joined again at the last decoder stage (training)
- (a) `src/models/plain_unet.py:17-19` (`_block`), `:29-30` (encoder), `:32-34` (decoder and output heads).
- (b) Brief 6 (raw adds +0.026 CC AUC); S3.
- (c) InstanceNorm outputs (h - mean_patch) / SD_patch. The mean and SD include air, skull and healthy brain, so the same cyst gets another value when the patch content changes.
  The input's "2.5 SD above this head" is lost after the first layer. A raw path to the 1x1 output layer restores it.
- (d) [E] rare_score 0 to +0.015, mostly CC and ET.
- (e) Nearly free: `layer_extract.py` already stores the first-norm means and SDs (`in0` to `in2`) and the raw features. Pass, both needed: `in0` predicts the patient-median cyst margin with cross-fitted R2 at least 0.10,
  and `dec0+raw` beats `dec0` in pooled CC AUC by at least 0.02. Else D dies.
- (f) The scored version of "raw on top of the network" was null (+0.0008 [-0.0050, +0.0062], ledger). New here: the network trains with the path. A linear 1x1 layer on raw input may still add little.

### E. Steadier InstanceNorm statistics at test time (CPU, existing checkpoints)
- (a) Every `InstanceNorm3d` in `src/models/plain_unet.py:18`, evaluation only.
- (b) Brief 2, 4, 5: both networks share this layer type, so a shared shift is possible.
- (c) If a feature has height a on a share f of the patch and 0 elsewhere, its normalised height is sqrt((1-f)/f): 9.9 at f = 0.01, 3 at f = 0.10. Large tissue is damped, and absent tissue amplifies noise.
  Test: mean = (1-q)*mean_patch + q*mean_train, same for SD, q = 0.25 and 0.5.
- (d) [E] Most likely null; if it works, CC voxel Dice +0.03.
- (e) CPU: 30 training patients per fold for the statistics (about 63 min), then 101 CC or ED patients at two values of q (about 84 min). Pass: between-patient SD of the cyst margin falls by at least 20%,
  within-patient AUC falls by at most 0.01, and CC voxel Dice rises by at least 0.03 with lower 95% bound above 0. Then run the absent patients for false alarms.
- (f) My own check goes against it: the cyst margin rises slightly with cyst volume (correlation +0.16), where the formula predicts a fall [M]. Volume is only a rough stand-in for f.

### F. One tumour-centred window for the names (CPU, existing checkpoints)
- (a) `sliding_window_inference`, `Bv18:2027`: keep it for the outline; take names from one extra window centred on the predicted tumour.
- (b) Brief 5: both networks share this inference path.
- (c) Windows step 64 voxels, and each has its own InstanceNorm statistics. Averaging saturated probabilities lets the most confident window win. One centred window gives one set of statistics and full context.
- (d) [E] rare_score -0.005 to +0.010.
- (e) First the free check: the 24-voxel shift test in `layer_extract.py`. If the median whole-patient margin change is under 1 logit, F dies. Else 259 passes, about 1.8 h.
  Pass: rare_score difference at least +0.008, lower 95% bound above 0.
- (f) Same network, same features: likely a small variance effect, like mirror averaging (+0.0061, not adopted).

### G. DROPPED after brief 8: pool the Dice sums over patients (training). Kept for the record.
- (a) `soft_dice_loss`, `Bv18:1894-1905`: sum intersections and volumes over both GPUs before dividing.
- (b) Brief 2, 4.
- (c) The Dice-optimal rule names a voxel when its true probability q exceeds D/2, where D is the best reachable Dice. With one Dice per patch, D differs per patient, so **the loss itself asks for a patient-dependent cut**:
  log(D/(2-D)) is -0.2 at D = 0.9 and -2.2 at D = 0.2. Pooled Dice asks for one cut for all. Also, with smooth = 1e-5, a patch without CC gives almost no Dice gradient against false CC; pooling restores it.
- (d) [E] rare_score -0.01 to +0.01; fewer CC false alarms.
- (e) Already failed on existing data: the theory explains about 2 logits, and offsets up to 2.5 logits give no useful gain for CC or ED (S6, brief 8). No GPU time.
- (f) Batch is 1 per GPU, so pooling covers 2 patients. The absent-class Dice arm (L) was null on the false-alarm part.

## 3. Looked at, not proposed
- New normalisation or tumour-relative channels: S4 and the closed T check.
- Patch sampling (`Bv18:1187`): the class is drawn evenly among those present, so CC patients already get CC-centred patches; hard-negative sampling was null.
- Any new output-side cut: S5, A8, A10, A11. Blocky or smoothed names: brief 9 says even perfect names at 8 voxels or coarser miss the ceiling.
- Contour or boundary losses: brief 10 gives no evidence either way.

## 4. Ranking
| Rank | Idea | Why | First cost |
|---|---|---|---|
| 1 | A contrast swap | only idea aimed at S1 and S2 together | 45 min CPU |
| 2 | C patient-specific relabel | uses S3 directly; no GPU | about 1 h CPU [E] |
| 3 | D raw path | same evidence as C; the test is nearly free | wait for layer job |
| 4 | B per-channel augmentation | real gap in the recipe, but DKFZ result is against it | 63 min CPU |
| 5 | F centred window | free pre-check | wait for layer job |
| 6 | E norm statistics | clean mechanism, contrary evidence | about 2.5 h CPU |
| - | G pooled Dice | dropped: effect too small (brief 8) | none |

**Bet: A**, and only if its CPU causal test passes. My chance that the CPU test passes: 60%. That a 5-fold run then shows a clear gain: 20 to 25% [E].
None of these is likely to fix ED. In missed ED patients the network's within-patient AUC is only 0.729 [M], so ED probably needs information the four images do not show clearly.
A and D fit in one GPU arm if both pass, but then the gain cannot be assigned to one of them.
