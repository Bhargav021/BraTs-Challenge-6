# Half the patients: is data the limit?

Frozen by `FROZEN.sha256` (this card, the splits, configs, kernel script and analysis). Not launched. Changes after the freeze go in a dated section at the end, with a new hash.

## Question
How much of the ET, CC and ED score comes from the number of different training patients?

## Why this test
- Naming the tissue inside a found tumour is where the rare-tissue score is lost (+0.299 rare_score if perfect, FINDINGS), and naming is good on training patients
  but poor on new ones (CC vs NET AUC 0.981 against 0.859). That is the pattern of too few examples, but it does not prove it.
- Loss changes, sampling, thresholds and extra channels are closed. Before paying for more or other data, measure whether patients are worth anything.
- We cannot add patients of this kind today, so we remove some. This is the only version of the test that needs no new data.

## Arms
| | P0 (done, not repeated) | H |
|---|---|---|
| Training patients per fold | 207 or 208 | 104 of the same patients, drawn once, stratified by CC and ED presence |
| Patches per patient and epoch | 4 | 8 |
| Updates | 72 epochs x 416 | same |
| Validation patients, seed, network, loss, augmentation, post-processing, scorer | | same |

Both arms train equally long. Only the variety of patients differs. The trainer code hash must equal P0's; the kernel stops if it does not.

## Fixed rules
1. Runs `HF0` to `HF4`, seeds 301 to 305, last epoch, one attempt each. No choice on validation.
2. **All five folds or no verdict.** Two weeks of quota: HF01 and HF2 first (about 11.6 h, estimate), HF34 after the 2027-01-02 reset (about 7.7 h).
   After three folds only validity is read, never a score. `score.sh` refuses to score fewer than five.
3. **Valid run:** completed, 72 epochs, at least 95% of 29,952 updates, at most 5% skipped steps, no load error, every case predicted,
   correct seed, split file and code hash. An invalid run is repeated with the same seed and code. No run is repeated because of its score.
4. **Primary:** D = rare_score(P0) - rare_score(H) in each fold; mean of the five, 95% interval from a paired t (4 degrees of freedom). Positive D means that more patients help.
5. Secondary, never decides: Dice in patients who have the tissue (more than 10 voxels), WT and TC Dice, NET Dice, CC false-alarm cases, pooled patient bootstrap.
6. No change to H, the splits, the scorer or this card after the first score is read.

## What each outcome means (exactly one applies)
| Verdict | Rule | Meaning | Next |
|---|---|---|---|
| MORE PATIENTS HELP | interval above 0 | Between 104 and 207 patients the score depends on patient variety | Look for more patients |
| FLAT | interval contains 0 and lies inside -0.04 to +0.04 | Doubling patients of this kind buys less than 0.04 | Change the information or the labels, not the count |
| INCONCLUSIVE | interval contains 0 and leaves that range | Not measured well enough | Report the bound; do not add folds or seeds to this arm |
| H BETTER | interval below 0 | Unexpected | Look for an error before any claim |

If D is above 0 but its whole interval is below 0.04, the verdict is still MORE PATIENTS HELP, reported as a small effect.

A positive result does NOT say that the network is good, that the gain continues above 207, that adult or other-hospital scans would help equally,
or that more epochs help. It says that this recipe, in this range, is limited by how many different patients it has seen.

## Prediction and power
Predicted D: +0.04 (a guess, no evidence), CC and ED more than ET, WT almost unchanged.
Chance of each verdict (`power.py`, estimates; the range covers extra run noise SD 0.03 to 0):

| True D | 5 folds: help shown | 5 folds: flat shown | 3 folds: help shown |
|---|---|---|---|
| 0 | 3% | 7% to 70% | 3% |
| 0.02 | 11% to 34% | 5% to 24% | 7% to 16% |
| 0.04 | 30% to 85% | 1% to 2% | 14% to 41% |
| 0.06 | 56% to 99% | 0% | 24% to 68% |
| 0.08 | 80% to 100% | 0% | 37% to 86% |

So three folds are not enough, and at the predicted size even five folds may end INCONCLUSIVE.
**Fallback, written now:** if INCONCLUSIVE, the only follow-up is a quarter arm (52 patients, 16 patches), with its own card. It covers two doublings, so its expected effect is about twice as large.

## Limits
- One draw of the half per fold: which patients were drawn is part of the noise.
- The folds share training patients, so the five differences are not fully independent.
- The P0 scores were known before this card. The halves were drawn without looking at them.
- rare_score hardly reacts to CC false alarms; they are reported next to it.

## Concept for this card: a learning curve
Plot the score against the number of patients. Still rising at the right end means more patients would probably help; flat means something else blocks.
Our case: 69 training patients per fold have a cyst. H sees about 35. If cyst naming hardly drops, cyst examples were not the problem.
