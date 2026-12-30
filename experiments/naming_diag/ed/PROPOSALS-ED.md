# ED: where it is lost and what could fix it (proposer, 2026-12-30)
All numbers are exploratory estimates on P0's 259 out-of-fold patients, with 95% patient-bootstrap intervals. ED Dice P0 = 0.161 (0.326 in the 59 patients with more than 10 ED voxels).

## Short answer
- **I found no fix that solves ED, and I now propose no cut-off.** My best cut passed the strict scorer (rare_score +0.0035 [+0.0013, +0.0063]), but its gain sits at the ED border, where the labels are least certain. It fails the new label-noise requirement, so I withdraw it (section 4).
- **The attached small ED network failed its CPU test**, by rules fixed before the run. Wide context added nothing over a version that sees no neighbours: -0.002 [-0.013, +0.008].
- Two items survive: a blinded reader check of whether the missed ED is visible (section 6, first), and an ED part inside Task 5 (section 5, a gamble, only if the reader sees the ED).

## 1. Where ED is lost (`err.py`, `err.log`)
| If only this error were fixed | ED Dice, all | In the 59 ED patients |
|---|---|---|
| P0 now | 0.161 | 0.326 |
| ED called NET | 0.491 | 0.702 |
| ED called background | 0.339 | 0.508 |
| NET called ED | 0.184 | 0.371 |
| The 29 false-alarm patients removed | 0.213 | 0.326 |

- P0 **misses** ED far more than it over-paints it. Average ED patient: 41% of true ED is called NET, 23% background, 33% ED.
- The "all" column also counts 31 patients with 1 to 10 ED voxels, so its perfect-fix values are flattering. Use the right column.
- **All or nothing.** 20 of 59 patients score exactly 0 (I first said 22: two more only round to 0). The 26 patients below 0.2 hold 64% of the naming gap. The gap is not held by a few: 30 patients hold 78% of it.
- ED called background is mostly an edge effect: 72% lies within 2 mm of P0's tumour (patient mean). It is a thin shell, not a missed region. The lead's cut test there failed at every size (`edge.log`: ED Dice 0.159 to 0.136), so a cut cannot recover it.

**The 20 zero patients (`zero.py`, `zero.log`)**
| Reason | Patients |
|---|---|
| P0's raw output has no ED | 3 |
| Raw ED was all removed by post-processing (400-voxel rule) | 11, of which 8 touched true ED |
| ED is left, but in the wrong place | 6 |

- **Removing the 400 rule would restore little.** Unfiltered ED Dice in these 20 averages 0.054. Restoring it perfectly, with no new false alarm, adds about +0.009 to ED Dice. Half of the 20 have at most 605 true ED voxels.
- **No sign rescues them from the false alarms.** False-alarm patients show *more* ED evidence than zero patients: the largest raw ED piece is bigger in the false-alarm patient in 89% of pairs (20 against 29). Any threshold that lets zero patients in lets false alarms in first.
- Among patients whose raw ED was removed, piece size does separate true from false (AUC 0.82, 11 against 44, p < 0.01 after correction for 9 signs). That is the size rule the ledger already tested and closed (400 to 200: about one false alarm per patient gained).

## 2. Does geometry or wide context name ED beyond P0? No reliable sign (`geo.py`, `fit.py`, `fit.log`)
ED against NET inside P0's tumour, patient-held-out. Change in AUC when added to P0's output:
| Added information | Logistic, all voxels pooled | Logistic, within patient (n = 54) | Trees, pooled |
|---|---|---|---|
| Geometry: depth, distance to ET/CC, thinness, place in head, side | +0.009 [-0.012, +0.029] | -0.012 [-0.032, +0.005] | +0.030 [+0.004, +0.056] |
| P0 maps and scans smoothed over 4 to 16 mm | +0.016 [-0.004, +0.039] | -0.010 [-0.038, +0.012] | +0.017 [-0.012, +0.049] |
| Same spot in the other half of the brain | +0.005 [-0.009, +0.022] | +0.000 [-0.014, +0.017] | +0.007 [-0.015, +0.033] |
| Everything | +0.020 [-0.005, +0.049] | -0.006 [-0.032, +0.020] | +0.015 [-0.011, +0.048] |
| Control: everything, shuffled inside the patient | -0.005 [-0.029, +0.021] | -0.026 [-0.039, -0.016] | +0.008 [-0.016, +0.040] |

- Geometry **alone** reaches 0.760 pooled (P0's output: 0.791), so the anatomy idea is right. P0 already knows most of it.
- One cell is above 0 (trees + geometry). It is one of many contrasts, trees start lower than logistic (0.776 against 0.791), and it is absent within patients (+0.005 [-0.010, +0.020]). I read it as a weak hint. The network below got the same inputs and did not turn it into Dice.
- Place in the head does not help to say **whether** a patient has ED: AUC 0.878 from P0's amounts, 0.874 with location (`dec.log`).

## 3. Ideas considered
| Idea | Verdict |
|---|---|
| A. Small ED network attached to P0 (your idea) | Small CPU version failed. Survives only inside Task 5, section 5 |
| B. ED head on P0's inner layers | Closed: no layer beats the output (best 0.755 against 0.765) |
| C. Paint the amount of ED that maximises expected Dice (not a network) | Small gain, but only at the border. **Withdrawn**, section 4 |
| D. Decide ED presence from location and tumour make-up (not a network) | Tested: no gain over P0's amounts |
| E. Let ED grow outside P0's tumour (not a network) | Tested: +1 to +4 logits outside gives 0.162 to 0.145. In the team lead's `edge.log`, the first step takes 61,588 background voxels for 29,613 ED voxels |
| F. Compare with the healthy side of the brain | Tested: no gain |
| G. Blinded reader for ED (not a network) | **Keep.** Most information per hour |
| H. Paint synthetic edema along white matter into ED-free patients | Untested. Parked: the similar cyst transplant arm hurt (-0.061), and it needs full retraining, where only +0.037 is detectable |
| I. Diffusion scans | The right information, but not in this dataset |

## 4. Tested and withdrawn: paint the amount that maximises expected Dice (`strict.py`, `strict.log`)
**Rule:** only where P0 shows ED after post-processing, ED = the top k voxels by calibrated p, with k maximising 2 x (sum of the top k p) / (k + sum of all p) ([RankSEG](https://arxiv.org/html/2206.13086) gives the theory). No tuning, no GPU.
| Strict scorer, 259 patients | rare_score change | ED Dice | False alarms ET/CC/ED |
|---|---|---|---|
| This rule | +0.0035 [+0.0013, +0.0063], up in 5 of 5 folds | 0.172 | 20 / 42 / 29 |
| Control: same patients, one global offset | +0.0020 [+0.0001, +0.0040] | 0.169 | 20 / 42 / 29 |

**Label-noise check (`zero.log`), ED Dice change in the 59 ED patients:**
| | All voxels | Without 2 voxels each side of the true ED border |
|---|---|---|
| This rule | +0.022 [+0.008, +0.038] | **+0.004 [-0.016, +0.024]** |
| Section 5 network, where P0 shows ED | +0.014 [-0.014, +0.041] | -0.034 [-0.075, +0.003] |

- No gain is shown away from the border, and three patients hold 52% of the net gain. So it does not name more edema; it moves the edge.
- It was also a post hoc choice among about ten ED rules, and the checkpoint score does not move (+0.0006 [-0.0007, +0.0021]).
- I did not run this border check on the plain +1.5 offset in `edge.log`. It should pass the same check before anyone adopts it.

## 5. Your idea: a small ED network attached to P0 (`net.py`, `net.log`, rules in `PRE-NET.md`)
**What I built:** it attaches to P0's output and gives one number per 4 mm block, a smooth shift of P0's ED margin. P0's fine detail stays, and the shift starts at 0.
- **Sees:** a 128 mm cube with the 4 scans, the 4 mirrored scans, P0's 5 maps and ED margin, tumour mask, position and tumour size (19 channels).
- **Could learn beyond P0:** a per-patient shift, and the shape and place of ED across the whole tumour. Those are the gaps we had measured.
- **Trained on:** half ED patients, half others; cross-entropy + Dice; 300 steps; 5 patient folds. **Control:** same inputs, but each block sees only itself.

| | ED Dice | ED patients | False-alarm patients |
|---|---|---|---|
| P0 | 0.162 | 0.326 | 29 |
| Control, no neighbours | 0.140 (-0.022 [-0.047, +0.000]) | 0.367 | 65 |
| Network with wide context | 0.138 (-0.024 [-0.049, +0.001]) | 0.378 | 72 |
| Network, only where P0 shows ED (post hoc) | 0.169 (+0.007 [-0.007, +0.022]) | 0.340 | 29 |
| Section 4 rule, for comparison | 0.172 (+0.011 [+0.004, +0.019]) | 0.347 | 29 |

- **Stop rules hit: both.** ED Dice was below +0.005, and held-out loss was worse than the control's (0.788 against 0.771).
- It learned "paint more ED", which a simple cut also does. It did not learn **which** patients have ED.
- **Limits of this test:** tiny network, 4 mm grid, 300 steps, and half-ED batches push it to over-paint. I also halved its width after the first version ran 11 minutes per fold; no held-out result had been read. It argues against the idea but does not disprove a full-resolution GPU version.

**What survives:** no separate ED model. Task 5 has the same input and attachment point, so ED is a part of it, at full resolution, with rules fixed now:
1. Patients drawn at their natural rate, not half ED. New ED only inside P0's tumour, and only in patients where P0 shows ED.
2. ED pass: at least +0.03 ED Dice over P0, lower bound above 0, at most 31 false alarms.
3. Stop after folds 0 and 1 if held-out ED loss is not below that of a no-context control. No GPU hours beyond Task 5's cap of 8.

**Label noise, training guard:** voxels within 2 of a true ED border get weight 0.25 in the loss, and patients with 10 or fewer ED voxels are not used as ED examples. Task 5 already counts each patient once and fixes the step budget. Scoring labels stay unchanged.
**Label noise, check:** ED Dice without 2 voxels each side of the true border must also rise, by at least +0.015 with a lower bound above 0. A gain only at the border counts as a fail. My CPU network fails this check (table in section 4); it was trained without the guard.

My estimate: about +0.01 ED Dice (+0.003 rare_score), and under a 10% chance of passing rule 2 and the border check together.

## 6. Keep, and do first: ask whether ED is visible at all (extends Task 4, no GPU)
**Problem it answers:** the 20 zero-score patients, and the 29 false alarms.
**Why labels are in doubt:** the challenge defines ED as very bright FLAIR signal that spreads finger-like, keeps brain structure and surrounds the tumour. NET is any other abnormal signal in the tumour region. Labels began as automatic segmentations that experts then corrected ([BraTS-PEDs 2023](https://arxiv.org/pdf/2407.08855v2)). A review calls infiltrating tumour and edema hard to tell apart on conventional MRI, with diffusion and perfusion more informative ([Scola 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10252005/)).
**Test:** one blinded sheet, 69 patients: the 20 with zero score, the 20 best-scored, the 29 false alarms. Split the zero group by size when reading the result: five have 20 or fewer true voxels. All four scans, no labels. Question: "Is there edema separate from tumour? Yes / no / unsure", then mark one point in it.
**Rules fixed now:**
- Reader says yes in at least 75% of the best 20 (otherwise the sheet is not valid).
- Yes in under 50% of the zero-score 20: ED is limited by label opinion. Stop all ED network work.
- Yes in at least 75% of them: the scans do show it, and P0 misses it. That justifies the GPU version in section 5.
- Yes in at least half of the 29 false alarms: many are label gaps, not model errors.

**Label noise:** nothing is trained, so no noise can be learned. The risk is one reader's own opinion. Guard and check: repeat 10 patients unannounced in the sheet; if fewer than 8 answers match, the sheet does not decide anything.
**Value:** with a perfect "no ED here" answer for the 29 false alarms ED Dice would be 0.213 instead of 0.161. That needs a reader for each patient, so it is not an automatic gain.

## 7. Order, and what would change my mind
1. ED added to the Task 4 reader sheet. 2. ED part of Task 5, only if the reader sees the missed ED. Nothing from this file goes into Task 2.
- **For a network:** the reader finds ED in most zero-score patients, or a context model beats its no-context control away from the border.
- **For more data:** the half-data study shows ED still rising with patients.

**Sources read:** RankSEG (first part of the paper; the result tables were not), BraTS-PEDs 2023 (label and annotation sections), Scola 2023 (first half). A related design, [Sequential 3D U-Nets](https://arxiv.org/pdf/1709.02967) (abstract and methods), feeds a first network's tumour output into separate tissue networks, but does it for ET and tumour core, not ED. I found no paper that isolates the gain of an ED-only add-on.
**Rerun:** `run.sh <script>`. I deleted the large intermediate files to free memory: run `geo` before `fit`, and `net` before `gate`. `zero` runs as is. `net` reuses the saved control `R_point.npy`.
