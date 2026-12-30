# Critique of PROPOSALS.md (critic, 2026-12-29)

[M] = measured, with the script named. [E] = estimate. "Ledger" = FINDINGS.md. All checks are exploratory and use the same 259 patients as the proposals.
My scripts are in this folder: crit_1.py + crit_2.py (contrast), crit_3.py (idea C on stored samples), crit_4.py (idea C on all voxels).
Not checked: nnU-Net default values (no web), anything that needs a forward pass, any half-data study score.
One process note: my first run of crit_1 hit a 115 s limit, over the one-minute rule. Later runs stayed under it.

## Verdicts
| Idea | Verdict | Main reason |
|---|---|---|
| A contrast swap | FIX | The contrast finding is real but weak. The kill test edits the true label shape, so a pass proves little. |
| B per-channel augmentation | FIX, low priority | Any network that uses T2W passes most of the test. |
| C patient-specific relabel | KEEP, move to rank 1, fix the test | Positive for CC in two proxies, but small on full scoring. |
| D raw path | REJECT for now | Half of its gate is nearly passed already by a known result whose scored version was null. |
| E norm statistics | REJECT | Contrary evidence, off-distribution edit, four settings and conditions to satisfy. |
| F centred window | REJECT unless the free check is large | Its averaging argument is wrong. |
| G pooled Dice | Stay dropped, but for another reason | The offset test does not test a training loss. |

## 1. The contrast finding (S1 to S3)

**S2 survives the artifact checks, but it explains little.** 77 patients with at least 50 true CC and 50 true NET voxels, all voxels, no sampling [M, crit_1, crit_2].
- Size: contrast against cyst margin, Spearman 0.37 [0.16, 0.57]. With volume and maximum depth held fixed: 0.35 [0.09, 0.55]. Size does not create it.
- Partial volume: use only cyst voxels at depth 2 or more, and NET more than 3 voxels from a cyst. 57 patients have enough such voxels.
  In those same 57, the correlation is 0.29 with the whole label and 0.25 with the core. The core interval includes 0 [-0.04, 0.51], but this is mostly the smaller sample.
- The gap is also there in the core: 1.55 in patients with recall under 0.2 against 2.35 in patients with recall over 0.6. Their core recall is 0.08 against 0.99.
  So the misses are not an edge effect.
- Label error is NOT excluded. A cyst label on tissue that looks like NET gives low contrast and low recall together. No check on these data can separate that from a hard cyst.
- Size of effect: a correlation of 0.37 is about 14% of the rank variance. 3 of the 25 missed patients have contrast above 1.69; 5 of the 24 patients with contrast at most 0.89 have recall over 0.6.

**S3 is mostly a selection effect.** The groups were chosen by the network's own failure.
Group by contrast instead, and the network beats T2W in the lowest third: median within-patient AUC 0.949 against 0.864 [M, crit_2].
Over all 77 patients T2W wins in 29, and the mean AUC is 0.906 (network) against 0.891 (T2W).
"Raw T2W knows what the network missed" is therefore not a general fact. It should not carry A or D.

**The important reading was missed.** In the lowest-contrast third the network ranks well (AUC 0.949) but recall is 0.18.
The order is good and the level is wrong. That is brief fact 2 again, not missing sensitivity to weak cysts. 10 of the 25 missed patients still have AUC of at least 0.90.

**S1 is right as a description, with a caveat.** The NET margin has a floor: probabilities are clipped at 1e-7, so it cannot pass about -16, and the 5th percentile of the patient medians is -16.1 [M].
A floor flattens the slope. "No common offset for CC" is likely but not proven by slope 0.26.

## 2. The brief
- Fact 5 is too strong. The intervals are wide: 0.92 at n = 11 gives [0.71, 0.98]; 0.96 at n = 7 gives [0.75, 0.99] (Fisher formula).
  The two networks also share most training patients, loss, architecture and preprocessing. "Not seed noise" is fair. It does not rank the four causes that follow it.
- Fact 2: the patient's own best cut is fitted on the same voxels it is scored on. Read it as a ceiling.
- Fact 6: the +0.026 AUC had a null scored version. AUC gains here do not predict score gains, so an AUC gate is weak evidence for any idea.
- Facts 8 to 11 are worded carefully. I found no error in how they are read.

## 3. Idea by idea

### A. Contrast swap: FIX
1. Problem: real, small effect (above).
2. Mechanism: partly wrong. The low-contrast patients are already ranked well. A teaches ranking under varied contrast and only hopes that the level follows.
   Drawing contrast from other training patients keeps the overall share of low-contrast cysts about the same. It only breaks the link between contrast, shape and patient. That may still help, but it is a weaker claim.
   Code: the edit runs after clipping to the 99.5th percentile (`preprocess.py`, `normalize`). In well-named patients 18% of cyst voxels already sit at the T2W cap [M]. Clip after the edit, or the network sees values that never occur.
3. Closed lever: a close relative of arm C. `cc_bank.py` also writes a donor's contrast relative to NET, with a blurred rim. The real difference is that no CC volume is added. Arm C scored -0.061, so the prior must be low.
4. Kill test: it can kill, but it cannot support.
   - The edit is painted with the true label, so it hands the network the outline of the answer.
   - T2W brightness is the main cue for a cyst. Any working network should respond. I expect a pass at about 85% [E], whether or not training with A helps.
   - It changes T2W only, while A changes four channels.
   - The two groups are chosen on recall, so some movement back to the middle would appear if a new window were compared with stored maps. Compare edited and unedited passes of the same window.
5. Gain: the proposer's +0.01 to +0.03 is below the detectable +0.037 to +0.05. The full run would most likely end undecided at 19 GPU hours.
6. Required changes: the label-free control and the paired fine-tune in section 4.

### B. Per-channel augmentation: FIX, low priority
- The gap is real in the code: one gamma exponent for all channels (`Bratsv18.py` l.917), no contrast, blur or low-resolution step. DECISIONS.md already records it as a known choice.
- The test measures whether T2W matters, not whether the network is fragile. "T2W alone moves the margin more than all channels" is also expected from a healthy network that uses channel relations.
- Better test: apply the change to T2W and measure the loss of CC Dice, not the size of the margin change. If Dice falls by less than 0.02 at both 0.75 and 1.25, B dies.
- Published nnU-Net results at the same CC level argue against a large gain, as the proposer says. The trainer used there is unverified.

### C. Patient-specific relabel: KEEP, rank 1
The idea is new against the ledger: A11 used only the margin and the T check fitted across patients. I ran two proxies.

**Stored samples, predicted tumour only, setting chosen by cross-fitting** [M, crit_3, count-weighted]:
| | Base voxel Dice | Change | False-alarm cases |
|---|---|---|---|
| CC (n = 76) | 0.486 | +0.027 [+0.010, +0.045] | 39 to 40 |
| ED (n = 51) | 0.468 | +0.022 [+0.008, +0.040] | 50 to 50 |

These samples leave out background voxels inside the predicted tumour, so they flatter the method.

**All voxels, D-019 post-processing, global Dice, random 138 of 259 patients** [M, crit_4]:
| | Base | After | Change | False-alarm cases |
|---|---|---|---|---|
| CC (n = 83 scored) | 0.233 | 0.243 | +0.010 [-0.003, +0.025] | 24 to 25 |
| ED (n = 61 scored) | 0.135 | 0.136 | +0.002 [-0.008, +0.012] | 16 to 18 |

- In patients who have CC the change is +0.026 (18 up, 8 down). The setting was picked from the first proxy, which used the same patients, so this is not clean evidence.
- Control: use the raw-channel rule of ANOTHER patient, with this patient's own midpoint. CC still gains +0.022 of the +0.027; ED gains nothing.
  So for CC the claimed reason, "a low-contrast cyst gets its own rule", is not shown. A common direction plus the patient's own midpoint does most of the work.
- The gain is not limited to rescued cysts: +0.035 at base recall under 0.2, +0.044 in the middle, +0.008 above 0.6.
- Objection (f) holds: 106 patients have enough CC seeds, but only 76 have CC. At least 30 patients without a scored cyst are therefore edited too.
- Pass rule: Dice changes of +0.010 and +0.002 suggest about +0.004 rare_score [E]; F1 and NSD were not run. The proposed +0.008 threshold would probably fail a real but tiny effect.

### D. Raw path: REJECT for now
- The `dec0+raw` gate asks for +0.02 pooled CC AUC. Raw on top of the network output already gave +0.026 (ledger), and its scored version was +0.0008. That half of the gate is nearly passed in advance and does not predict score.
- The other half fits up to 64 statistics per layer on under 100 patients and asks for R2 of 0.10. It has little power and can fail by chance.
- The first skip connection already carries fine detail to the last decoder stage. The mechanism needs the patch mean to matter, which the shift test in `layer_extract.py` measures directly.
- Reopen only if that shift test shows a median whole-patient change of at least 2 logits.

### E. Norm statistics at test time: REJECT
- The formula is correct (9.9 at 1%, 3 at 10%), but only for a feature that is constant on the tissue and zero elsewhere, in one layer.
- The proposer's own check has the opposite sign. Mixing in training statistics also gives every later layer inputs it never saw.
- 2.5 CPU hours for an idea its author expects to be null is poor use of the laptop.

### F. Centred window: REJECT unless the free check is large
- "Averaging saturated probabilities lets the most confident window win" is wrong. An average of probabilities is bounded and weighted by position. Averaging logits would favour the confident window.
- Two different networks averaged gave no gain (brief 5). Two windows of one network differ less.
- Let the shift test decide: under 1 logit, close it.

### G. Pooled Dice: stay dropped, correct the reason
- The threshold maths is right (log odds -0.2 at D = 0.9, -2.2 at D = 0.2).
- "Already failed on existing data" is not valid. One global offset after training does not test a loss that asks for a different cut per patient.
- The better reason: the loss sees training patches, where Dice is high, so the spread it asks for is small. Arm L was also null. No GPU time is right.

## 4. Where I would spend effort

### First: C, as a simple post-processing arm (CPU, about 10 minutes for 259 patients [E])
- Freeze before running: seeds with |margin| over 2 and at least 20 per side; pooled within-patient covariance; edit only voxels with |margin| under 5; weight cross-fitted from {0, 1, 2, 4}; D-019 after.
- Arms: P0; C with the patient's own rule; C with a common direction and the patient's own midpoint; C with a common direction and a common midpoint.
- Metric: rare_score from `evaluate.py`, 259 patients, case bootstrap.
- PASS: own rule minus P0 has a lower 95% bound above 0, CC false-alarm cases at most 45, ED at most 31.
- The patient-specific claim is allowed only if own rule also beats common direction plus common midpoint with a lower bound above 0.
- Say in the write-up that the setting was explored on these patients. Expected size +0.003 to +0.006 [E]: a small add-on, not a fix for naming.

### Second: A, only with a control that does not use the label
- Step 1, about 65 minutes of CPU [E]. Inside the PREDICTED tumour, stretch T2W around the median of the predicted NET: x' = med + 1.5 (x - med), clipped to the cap.
  Run unedited and edited passes of the same centred window on the 77 CC patients and the same number of CC-free patients.
- PASS, all three: median recall in the lowest-contrast third rises by at least 0.15; mean CC Dice in CC patients rises by at least 0.03 with a lower 95% bound above 0; CC-free patients with a new false alarm at most 5%.
- If the proposer's label-based edit works and this one does not, the edit itself carried the answer, and A dies.
- Step 2, only after a pass: paired fine-tunes from the P0 checkpoints, 12 epochs, with and without A, five folds. About 6.5 GPU hours [E], against 19. Fine-tune run noise is about 0.007 (ledger).
- PASS: rare_score difference has a lower 95% bound above 0 and CC false alarms are at most 5 cases above the control arm. A null here does not fully exclude a gain from scratch training; accept that risk in advance.

## 5. What the proposer missed
**The label-free stretch in step 1 is an idea in its own right.** It needs no training, changes the input and not the output, and so is not one of the closed output-side cuts.
It targets exactly the patients who are ranked well but cut wrongly. If it passes, it can be scored directly as a test-time arm. My chance that it gives a scored gain: 15% [E].

**A reader check for label opinion.** Take the 10 missed patients with within-patient AUC of at least 0.90 and the 15 with less, and show the T2W and T1C slices to a radiologist without the label.
If the second group is not called cyst, no training change can fix it, and the ceiling for CC should be lowered before more GPU time is spent.

**Overall:** I would not trust the case for A yet, because its test gives the network the outline of the answer. Nothing proposed here is likely to close more than a small part of the +0.299 naming gap.
