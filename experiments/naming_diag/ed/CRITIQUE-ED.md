# ED: critique of the proposal (critic, 2026-12-30)
All numbers are exploratory estimates: 259 P0 out-of-fold patients unless stated, 95% patient-bootstrap intervals. "ED patients" = the 59 with more than 10 ED voxels.
My scripts and logs are `crit_*.py` and `crit_*.log` beside this file. No half-data score was read, no network was trained, and no R1 score was computed.

## Short answer
- **The +0.0035 of the expected-Dice cut is computed correctly, but it is not confirmed.** Its special part, a different cut per patient, is not shown to help.
- **The failed ED network is good evidence against that small network, not against every ED network.** Retraining with other batches would probably not rescue it.
- **Adopt neither cut now.** Carry one candidate, the plain +1.5 offset, to one frozen check. The proposer has since withdrawn the cut: right outcome, partly wrong reason (section 9).
- **I found no training change that I would start on a GPU today.** One idea is left, at about 7%. Its CPU test showed no benefit.
- **New fact:** a network scores ED Dice 0.61 on patients it trained on; P0 scores 0.33 on the same patients when they are unseen. More fitting pressure on ED labels is the wrong direction.

## 1. Claim 1: the expected-Dice cut
**What is sound**
- No direct leakage: the 6 calibration parameters for a fold are fitted on the other four folds (`strict.py`).
- One weak indirect path exists. The networks behind those four folds did train on the scored patients. With 6 parameters I expect this to be negligible; I did not measure it.
- Overall calibration is good: predicted ED sums to 1,442,056 voxels, true ED to 1,438,285.

**What is weak**
1. **Calibration per patient is poor, and the rule depends on it.** In the ED patients, predicted / true ED volume runs from 0.2 to 22 (10th to 90th percentile).
2. **The control was not matched.** The cut may paint outside P0's tumour, and 39% of its added voxels are there. The control offset may not.
3. **With a matched control the per-patient part is unproven.** One fixed cut on the same calibrated p, same patients, same reach: ED Dice 0.170. Expected-Dice cut: 0.172. Difference +0.0024 [-0.0012, +0.0061] (`crit_fair.log`).
4. **The gate was added after the ungated rule failed** (ED Dice 0.103, 131 false-alarm patients). The proposer says so. The interval +0.0013 to +0.0063 does not include that choice.
5. **Choosing among rules costs part of the gain.** I let four folds choose between P0 and four rules, then scored the fifth: +0.0032 [-0.0001, +0.0071]. This covers only the rules with saved strict scores, not all of the roughly ten tried.
6. **The size is small.** +0.0035 is far below the +0.01 that the brief calls detectable, and the checkpoint score does not move.

## 2. Claim 2: the attached network fails
**Was the test fair? Partly.**
- **Half-ED batches:** a real bias. I removed it by refitting the network's saved correction together with P0's output on the other folds. The wide-context network then adds nothing: ED Dice +0.0001 [-0.0002, +0.0004] over the same rule without it, held-out log loss 0.14711 against 0.14716. So the batches do not explain the failure.
- **300 steps:** too short to be final. Training loss of the context network (0.80 to 0.87) is about that of the control (0.82 to 0.86), so it had not learned to use context even on its own training patients.
- **The control differs in more than context:** other widths, no normalisation layers, and full cubes instead of 96 mm crops. "Context adds nothing" is therefore not cleanly isolated.
- **4 mm grid and shift-only output:** a real limit. Perfect names per 4-voxel block recover +0.112 of the +0.299 rare_score ceiling. A smooth shift is not the same as block names, so this is a guide and not a hard ceiling.
- **Stop rules:** fixed before any held-out result, and both were hit. The width change is disclosed. The gated row (+0.007) is post hoc and its interval includes 0.

**It rules out:** a small, coarse, briefly trained add-on on P0's maps, also after its over-painting is corrected.
**It does not rule out:** a full-resolution second stage trained for thousands of steps, or a change in how P0 itself learns.
The earlier pilot (17-voxel view, 700 steps) also gave no gain. Two failures lower the odds for Task 5 on ED; they do not close it.

## 3. A correction to the zero-score patients
- 20 score exactly 0 (as the proposer now says) and two more score 0.002. 10 of these 22 have at most 400 true ED voxels. **No** patient in that size range scores above 0. D-019 removes ED pieces under 400 voxels, so a correct small answer is deleted. Size 200 was already tested and not adopted.
- **The other 12 (10 exact zeros and those two) are the real failures.** A reader sheet should judge these 12 apart from the 10 tiny ones.

## 4. Expected-Dice cut or plain +1.5?
| Strict scorer | rare_score change against P0 | ED Dice change | False alarms ET/CC/ED | Without its 3 most helpful patients |
|---|---|---|---|---|
| Expected-Dice cut | +0.0035 [+0.0013, +0.0063] | +0.011 | 20/42/29 | +0.0019 |
| Plain +1.5 | +0.0054 [+0.0007, +0.0113] | +0.012 | 20/42/30 | +0.0012 |
| +1.5 only where P0 shows ED | +0.0020 [+0.0003, +0.0039] | +0.007 | not printed | +0.0010 |

- Cut minus +1.5, patient by patient: -0.0018 [-0.0078, +0.0029]. **The data cannot separate them.**
- The cut is steadier. The offset is one number, needs no calibration and stays inside the tumour.
- More than half of the offset's gain (+0.0033 [-0.0008, +0.0089]) comes from 20 patients where P0 showed no ED. One patient supplies about 0.0017 of the total.
- **Decision: neither enters the baseline now. Freeze +1.5 as the single candidate** because it is simpler and not measurably worse. Drop the cut. Taking both forward would be another choice on the same patients.

**What an honest confirmation is**
1. **Best: new labelled patients.** We have none.
2. **Usable: the five half-data networks, after all five folds are officially scored.** They are other networks and cover all 59 ED patients. Freeze now: +1.5, D-019, strict scorer. Pass: rare_score lower bound above 0 and at most 2 extra ED false-alarm patients. They train on half the patients, so a fail there is weaker evidence than a pass.
3. **The 39 R1 maps can only veto.** Drop +1.5 if rare_score falls; a rise proves little. Reasons:
   - They hold 7 ED patients. If the true gain were 0, "change at least 0" would still pass in about 36% of draws (43% for the cut).
   - On P0's maps these same 39 already show +0.0122 for +1.5 and +0.0012 for the cut. The two networks shift ED margins alike (correlation 0.96, n = 7), so the outcome is partly known.
   - The proposer's "beats it by 0.002" rule cannot choose between the two: the SD of a 39-patient draw is 0.003 to 0.007.

Options 2 and 3 test another network on the **same** patients. Neither removes the choice made on these patients, so say this wherever the number appears.

## 5. The fix both sides missed: how training treats ED
**New measurement (`crit_train.log`).** B0 epoch 90 on the 52 ED patients it trained on, against P0 on the same patients unseen:
| | Trained on | Unseen (P0) | Gap |
|---|---|---|---|
| ED Dice (52) | 0.610 | 0.330 | **0.280** [0.215, 0.348] |
| CC Dice (75) | 0.643 | 0.414 | 0.229 |
| ET Dice (149) | 0.759 | 0.649 | 0.110 |

- Nine of the 12 large failures are in B0's training set. There B0 reaches 0.42 to 0.81 on them (mean 0.63); P0 gives 0.00.
- So the network can fit those labels, but what it learns does not carry over. That fits label noise. It also fits real signs that are rare across patients. **This cannot tell the two apart.**
- Limits: two different networks (B0: 220 patients, 90 epochs; P0: about 207, 72). An earlier readout with 7 validation ED patients showed no ED gap in AUC (0.852 train, 0.860 validation).

| Training idea | Tried before? | Verdict |
|---|---|---|
| Region targets (whole tumour, core; ED = the rest) | v14 and v15, but with **the wrong label map** (D-003): their "core" held ED and left out NET. That is not a fair test; the literature note's "already tried, skip" should be corrected. Never run in B0 (D-014: "own run later") | Open, but wrong direction. Calling all ED "core" costs only 0.07 in the core Dice term (median), against 1.0 in today's ED term. P0 already under-paints ED. On adult data the published gain is 86.09 to 86.73 mean Dice, with ED not scored |
| Two-step names (tumour, then tissue) | Dual head v16 to v18 (v17 never trained, v18 unstable). In B0's loss: arm B | Arm B is this idea with equal tissue weights. ED ranking 0.860 to 0.894 (n = 7, not significant), ED Dice -0.012, rare_score -0.051. Closed by D-022 |
| More ED patches | Forced patches already pick evenly among the tissues present | No. Hard-negative sampling was null, and half-ED batches over-painted here |
| Dice penalty when ED is absent | Arm L | Null |
| Change the 400-voxel rule | ED-1, ED-2 | Closed |
| Random brightness per tissue, against memorising | Not in P0; planned as Task 5's second arm | No ED support. The patient's ED and NET brightness explain none of P0's ED margin shift (cross-validated R2 -0.10 to -0.03, n = 50 or 51; linear test only) |
| Replace doubtful ED labels by predictions (ADELE style) | No | Reject. P0 mostly calls true ED "NET", so this would write P0's own error into the labels. Teacher maps from other folds have also seen the scored patients: leakage |
| Blurred border labels (SVLS) | No | Reject as published: a blur shrinks thin ED. In its BraTS 2019 table Dice barely moves (whole tumour 0.892 to 0.894); surface Dice rises |
| **Accept either name at the ED-NET border** | No | The one idea that survives, weakly. Section 6 |

## 6. The one surviving idea: a border that accepts ED or NET
- **Measured problem:** 49% of "ED called NET" errors lie within 1 voxel of true core, against 32% of all ED (patient mean). Forgiving ED-NET swaps within 1 voxel of their true border lifts ED Dice in ED patients from 0.326 to 0.529. This is an oracle that uses the truth. ED is so thin that it does not prove the border labels are noisy.
- **Exact change:** in `NnUNetLoss`, for voxels within 1 voxel of a true ED-NET border, cross-entropy uses -log(p_ED + p_NET), and the ED and NET Dice terms skip them. All else as in P0. No new layer; inference unchanged.
- **Why it is not closed:** the ledger, DECISIONS and probe protocols hold no softer border treatment. Unlike arm B it gives no tissue extra weight.
- **Label-noise guard:** it removes pressure exactly where two raters would most likely differ, and it does not pull towards NET.
- **Check that reveals noise fitting:** ED Dice on trained-on minus held-out patients, for both arms. A good result shrinks the gap by raising held-out Dice. If only trained-on Dice rises, it is noise fitting: stop.
- **CPU kill test, done (`crit_readout.log`, 41 patients):** I refitted ED-NET readouts on four of P0's inner layers without the border voxels. Against leaving out as many random voxels, within-patient AUC changed by -0.003 to +0.007, and every interval includes 0. **No support.** A readout cannot show what the loss would do to the features, so this lowers the odds but does not close the idea.
- **Smallest GPU test, only if the user wants the gamble:** fine-tune each P0 checkpoint for 12 epochs with and without the change, same seeds. About 6.5 GPU hours per arm, 13 in total (estimate).
  - **Stop after folds 0 and 1** (about 5 hours) if held-out ED-NET AUC away from the border is not above the control's.
  - **Pass:** rare_score at least +0.012 with lower bound above 0; ED Dice at least +0.03; false alarms at most 45 CC and 31 ED; whole-tumour and core Dice down by at most 0.005.
  - The +0.012 comes from fine-tune run noise of about 0.007 SD (3 pairs), so it is itself rough.
- **Expected gain (estimate):** +0.00 to +0.02 ED Dice. **Probability of a pass: about 7%.** I found no second idea that passes its own cheap check.

## 7. Ranking
1. **+1.5 offset, frozen:** no GPU time. About 50% to pass the half-data check (my judgement). Worth about +0.003 to +0.005 rare_score. It does not solve ED.
2. **Half-data result:** already running. If ED still rises with patients, more labelled patients is the best-supported lever.
3. **Task 5 with ED as a passenger,** judged against P0 plus the accepted cut. I agree with the proposer's natural patient mix. About 5 to 10% for a clear ED gain. Replace its "+0.015 without the border" rule by the two tests in section 9.
4. **Either-name border loss:** about 7%, 13 GPU hours. Not now.
5. **Separate ED network, region targets, label replacement:** no.

## 8. Recommendation
**Do first:** write a short card today that freezes +1.5, uses R1 only as a veto and the half-data maps as the check. Until it passes, D-019 stays as it is.
**Then wait for the half-data verdict before spending any GPU time on ED.**
**Stop:** new ED cuts, gates and piece rules on these 259 maps (each new try makes the next "pass" less believable); separate ED networks; any loss that pushes ED labels harder.
**Tell the user plainly:** the ED failure is real and was not neglected, but we have no fix with good odds. Without a radiologist we cannot say how much of it is label opinion.
**What would change my mind:** new labelled patients, a reader who sees the ED in most of the 12 large failures, or a second-stage network that beats a matched no-context control on held-out loss.

## 9. Added later: is the proposer's border check fair? (`crit_band.py`, `crit_band.log`, the 59 ED patients)
The check drops 2 voxels on each side of the true ED border. That band holds 55% of true ED voxels pooled, 75% per patient; 10 patients keep none.
| ED Dice change against P0 | All voxels | Border dropped | True ED shrunk by 1 voxel | True ED grown by 1 voxel |
|---|---|---|---|---|
| Expected-Dice cut | +0.022 [+0.007, +0.038] | +0.004 [-0.016, +0.026] | +0.006 [-0.008, +0.021] | +0.033 |
| Plain +1.5 | +0.026 [+0.012, +0.044] | **+0.031 [+0.005, +0.065]** | +0.023 [+0.006, +0.046] | +0.025 |
| Known-true fix: 5% of missed ED restored | +0.045 | +0.025 [+0.016, +0.037] | +0.025 | +0.027 |

- **Weak power, as you suspected.** A true gain keeps about 57% of its size here. A real gain as small as the cut's would pass only about 21% of the time, so the failed check alone refutes nothing.
- **It also does not measure noise fitting.** The cut has 6 parameters fitted on other patients, so it cannot memorise a patient's label errors. The check asks where the gain sits.
- **The withdrawal is still justified, on other evidence:** the gain depends on how generously ED was outlined (last two columns). Away from the border the cut adds 26,267 right and 89,191 wrong voxels (+1.5: 22,488 and 38,415). A fixed cut does about as well (section 1).
- **+1.5 passes the check the proposer asked for.** But without its 3 most helpful patients the border-dropped gain falls to +0.007, and its lead over the cut there is not clear (+0.026 [-0.001, +0.061]). It stays a candidate, not a fix.
- **Better test for a fixed rule:** rescore with the true ED shrunk and grown by 1 voxel and with a random border wobble. Require a gain above 0 in all three. +1.5 passes (wobble +0.024 [+0.012, +0.039]); the cut fails when ED is shrunk. This was also run after the fact.
- **Better test for anything trained (not run):** plant known errors. Swap ED and NET names in a few random blobs of the training labels, train, and count how often the network repeats the planted name instead of the original. Compare with P0's recipe on the same blobs. A fix must not repeat more, and held-out Dice must rise.

**Sources read:** [Isensee 2020](https://arxiv.org/pdf/2011.00848) (region targets, Table 1); [SVLS](https://arxiv.org/pdf/2104.05788) (results section, Table 1); [ADELE](https://arxiv.org/html/2110.03740v2) and [SLAug](https://arxiv.org/html/2211.14805) (through a page summary, not in full). ADELE's own authors warn of harm when the first labels are poor. SLAug was tested on shifts between scan types, not on label noise. I found no pediatric study that compares region and label targets for ED.
