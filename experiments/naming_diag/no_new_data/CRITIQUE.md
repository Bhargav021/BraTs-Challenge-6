# Critique: better CC and ED without new labelled patients (critic, 2026-12-30)

All numbers are exploratory estimates on the 259 P0 out-of-fold patients, built from `scorecard.json`, P0's saved label maps and DKFZ's `summary.json` files.
"Dice" is strict global Dice per patient, not the lesion-wise challenge score. "Has the tissue" means more than 10 true voxels (ET 175, CC 86, ED 59 patients). Intervals are 95% patient bootstraps.
No network was run, no half-data file was opened, and I did not score the proposed voxel vote, so that test is still unseen.

## Are we looking at the wrong spot for CC and ED?

**Mostly no. The largest loss is still in patients who really have the tissue, where P0 gives the wrong name or misses it. False alarms are a real but smaller problem.**
The proposal's loss table is computed correctly, but it makes false alarms look bigger than they are. We were wrong in one way: one CC or ED number mixes three problems, and part of it (specks of 1 to 10 voxels) cannot realistically be won.

I found no zero-GPU fix with good odds for patients who have CC or ED.

## Verdicts

| Idea | Verdict | Main reason |
|---|---|---|
| Finding: training length is not the missed spot | Change the wording | The long standard recipe does not rescue CC or ED. Length alone was not tested |
| Finding: the measure is where we should have looked | Change | The shares are right, the conclusion is too strong |
| 1. Vote of independent networks | Change, run once on CPU | The tested version only deletes tissue. The proposed version was never tested. About 10% to pass |
| 2. PeTu cyst model | Change: no GPU now, small CPU pilot at most | Useful gain about 3 to 5%. The kill rule can pass on plain T2W brightness |
| 3. Report the loss in parts | Keep, add one column | Cheap and useful |
| 4. Pretrained encoder (arm E) | Keep parked | A FLAT half-data verdict does not refute it |

The probabilities in this file are my judgement.

## 1. The loss split

**Recomputed: the Dice table is correct.** Every count and share matches.

**The scorer treats 1 to 10 voxel lesions differently in Dice and in F1** (`Evals/src/metrics/evaluate.py`, lines 176 to 182):
- Dice and NSD: a patient with only specks is scored like any other, so a missed speck gives 0.
- `f1_ckpt`: a missed speck is ignored. A patient with only specks and no prediction is left out. If P0 predicts something there that does not match, the patient scores 0.
- So 31 ED patients with only specks count in Dice, but 5 count in `f1_ckpt`. For CC it is 21 and 13.

**The split for rare_score** (one third each of `f1_ckpt`, Dice and NSD):

| Share of lost rare_score | False alarm | 1 to 10 voxels | 11 to 400 | Over 400 |
|---|---|---|---|---|
| ET | 18% | 11% | 19% | 52% |
| CC | 37% | 16% | 18% | 29% |
| ED | 32% | 23% | 10% | 35% |
| All three | 30% | 17% | 15% | **37%** |

It holds roughly. Specks weigh less for ED than in Dice (23% against 31%), and large lesions weigh more.

**A share of the loss is not what a fix would gain.** When a false alarm is removed, the patient leaves the average instead of scoring 1. What each perfect fix would give:

| Perfect fix (uses the truth) | rare_score | CC Dice | ED Dice |
|---|---|---|---|
| Remove every false alarm | +0.066 | +0.091 | +0.052 |
| 11 to 400 voxels | +0.113 | +0.153 | +0.084 |
| Over 400 voxels | **+0.268** | +0.196 | +0.250 |
| 1 to 10 voxels | +0.111 | +0.140 | +0.261 |

- Large lesions are worth about four times as much as false alarms. This agrees with FINDINGS: true names inside the tumour +0.299, a perfect presence reader +0.078.
- False alarms and wrong names are not separate problems. 69% of the CC false-alarm pieces sit on NET (FINDINGS, A12).
- 13 of the 21 CC speck patients also have a CC prediction. In practice they are false alarms too.

## 2. The DKFZ comparison

**What holds**
- **The predictions are out-of-fold.** I read `splits_final.json`: 261 patients, five folds, no overlap between training and validation. For both networks, the scored patients are exactly the validation patients of that fold.
- Each patient ID appears once, so I see no patient leak.
- The labels match: same four label values, and true volumes differ in only 5 patients for ET, 2 for CC and 0 for ED.
- Dice is the same formula. A false alarm scores 0 and an empty-empty patient is skipped, as in our scorer.
- The table values and intervals reproduce.

**What is not comparable**
- **Post-processing.** P0 has D-019, DKFZ has none. I scored P0's raw maps to remove this difference:

| Mean Dice, patients with the tissue | P0 after D-019 | P0 raw | DKFZ plain | Plain minus P0 raw |
|---|---|---|---|---|
| ET | 0.642 | 0.670 | 0.674 | +0.003 [-0.016, +0.021] |
| CC | 0.393 | 0.401 | 0.325 | -0.077 [-0.127, -0.032] |
| ED | 0.326 | 0.347 | 0.313 | -0.034 [-0.080, +0.012] |

- **So "ET may gain a little" from the long recipe is wrong.** The +0.032 is the price of D-019 in patients with ET, not a training effect.
- **Mirroring.** nnU-Net's own validation averages mirrored copies ([trainer source](https://raw.githubusercontent.com/MIC-DKFZ/nnUNet/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)); P0 does not. This can only be expected to help DKFZ a little.
- **Caution.** DKFZ paints less CC in these patients (51% of the true volume, P0 63%) and has fewer false alarms (24 and 16 patients, P0 raw 70, after D-019 43).
  Over all scored patients the networks are level: CC 0.225 for P0 against 0.213 and 0.222; ED 0.161 against 0.169 and 0.164. Part of the CC gap is a more careful network, not a worse one.

**Does "training length is not the missed spot" follow?**
- Supported: a standard recipe with about 8 times the updates ends at the same CC and ED level. B0's flat CC from epoch 50 to 100 points the same way.
- Not supported: that length itself has no effect. Patch, sampling, folds and mirroring changed too.
- The flat validation loss in P0's log is weak evidence. It is one patch per patient, and the learning rate falls to almost 0 at the end, which flattens any curve.
- **Better wording:** "A much longer standard recipe does not rescue CC or ED, so we should not spend GPU hours on it."

**"The same patients fail" is true for CC but only half true for ED.**
- CC: 25 patients fail and 18 of them have at most 400 voxels. Of the 7 larger ones, both DKFZ networks fail on 6.
- ED: 22 fail and 10 have at most 400 voxels. Of the 12 larger ones, both DKFZ networks fail on only 6. In 5 of the 12, at least one DKFZ network reaches 0.32 to 0.51.
- This is the one hopeful sign for patients who have ED. It rests on 5 patients.

## 3. The vote

**The published vote numbers contain an error.** `cmp.py` gives `f1_ckpt` = 0 to a patient who has only specks and loses the prediction. The scorer leaves that patient out. Corrected:

| Rule | Proposal | Corrected rare_score change | CC / ED Dice in patients with the tissue |
|---|---|---|---|
| k = 1 | +0.011 [-0.001, +0.023] | **+0.0141 [+0.0012, +0.0268]** | 0.393 to 0.348 / 0.326 to 0.312 |
| k = 2 | +0.004 [-0.015, +0.022] | **+0.0103 [-0.0074, +0.0290]** | 0.393 to 0.309 / 0.326 to 0.293 |

The k = 1 interval now excludes 0. This does not rescue the rule, for the reasons below.

- **Does the gain come only from deleting tissue? Yes, by construction.** Rules k = 1 and k = 2 can only empty a patient. Deleting only the false alarms gives +0.028; the real tissue lost costs about half of that.
- **What happens in patients who have the tissue? They lose.** k = 1 empties 13 CC and 6 ED patients. Seven of the 13 CC patients had Dice from 0.31 to 0.85.
- **Is it a repeat of the closed gates? In effect partly, in information no.** I emptied the same number of patients using P0's own volume: rare_score -0.0048 [-0.0187, +0.0078]. Other networks know something P0's volume does not.
- **It fails the proposal's own kill rule already.** CC falls by 0.045 against a limit of 0.01. That is why the proposal switches to a voxel vote.
- **The voxel vote was never scored, so the +0.011 is not evidence for it.** With three votes and P0 as tie-breaker, it simply means: where the two DKFZ networks agree, take their label; otherwise keep P0's.
  Those two networks are much alike (patient Dice correlation 0.90 for CC, 0.87 for ED) and are worse than P0 on CC. I expect CC to move towards their 0.32, which breaks the 0.01 limit.
- **Is it a valid test? Only as a filter.** Each network is unseen for each patient, so there is no direct leak. But all three learned from mostly the same patients, and the rule was written after its relatives were scored on these 259.
  The interval does not include that choice. A pass makes a candidate, not a result.
- **The kill rule is not complete.** It has no limit for ET Dice, for false alarms, or for NET, TC and WT. It does not separate "fewer false alarms" from "better segmentation". It does not say what follows a pass. Section 7 fixes this.
- **Cost of our own version:** a pass would not justify 38 GPU hours. DKFZ differs from P0 in recipe; two more P0 seeds would be more alike, so their votes would probably carry less.

## 4. PeTu

- **CPU version: yes.** `Inferer(device="cpu")` is supported in its [source](https://github.com/BrainLesion/PeTu/blob/main/petu/inferer.py), and one fold is used. Torch is not in the laptop's system Python. CPU time per patient is unknown, so time one patient first.
- **The 1 to 2 GPU hours may be too low.** P0's 7.9 s per patient is without mirroring. PeTu does not switch mirroring off, and nnU-Net's predictor normally has it on. With 8 copies at P0's speed, 259 patients take about 4.5 hours.
- **Missed in the proposal:** the paper reports that this model was tried on a BraTS dataset and reached whole-tumour Dice 0.69 (it does not say which set). P0 has 0.884 on ours. The authors also describe BraTS-PEDs as skull-stripped, which ours is not.
- **The kill rule can pass for the wrong reason.** P0's margin plus raw image values already raises the CC AUC by +0.026 [+0.005, +0.049], yet the scored relabel was null (FINDINGS, T check).
  PeTu's cyst map could pass by repeating T2W brightness. The baseline must be P0 plus raw intensities, and a strict score must follow.
- **The prize is small.** Only 7 of the 25 failed CC patients have more than 400 voxels. Raising those 7 to Dice 0.5 adds about 0.023 to CC Dice, or about 0.008 to rare_score.
- **Judgement:** 15% for the AUC test is fair, but 3 to 5% for a useful score gain. **Not worth GPU hours now.**
- **If the user wants it:** CPU, unchanged weights, the 25 failed CC patients plus 25 random cyst-free ones.
  Continue only if its cyst map reaches Dice 0.1 in at least 5 of the 25, including 2 of the 7 larger ones, and it paints a cyst over 50 voxels in at most 7 of the 25 cyst-free patients.

## 5. Ideas 3 and 4, and the T2W update

- **Idea 3, keep.** Add the "perfect fix" table next to any table of shares. Without it, a share is easily read as a possible gain.
- **Idea 4, keep parked, change its rule.** FLAT would mean that doubling this kind of patient buys less than 0.04. It would not show that outside features are useless. INCONCLUSIVE is a likely outcome and has no rule here. My default: do not run arm E on either result without its own card.
- **T2W update: agreed.** The numbers match `RESULTS.md`, the fail stands, and training with contrast changes should not be promoted. Looking for the source of the +0.0080 has low priority.

## 6. What is missing

1. **Our own second set of networks.** After the half-data verdict, HF0 to HF4 give another unseen prediction for every patient, with no licence limit and no extra GPU time.
   They are weaker, share our recipe and saw half the patients. They can support or veto a vote but not prove it. Do not touch them before the verdict.
2. **A reader for a few patients.** This is the only direct test of label noise. The cyst sheet is built. For ED, the 12 larger failures come first, above all the 6 where all three networks fail. It needs a radiologist, so it is the user's call.
3. **A floor on what can be won.** A model that is perfect except on specks reaches CC Dice 0.80, ED 0.66 and rare_score about 0.86. Report progress against that, not against 1.

## 7. Recommended next step: one voxel vote, once, on CPU

**Why run something with 10% odds?** It costs no GPU time and its result is not known yet. A fail closes the vote and also the plan for two more P0 seeds (about 38 GPU hours). The download is about 8 MB; I did not time the scoring. Start it only when the laptop job has ended.

**Rule to freeze on a card before any download**
- Networks: P0 raw maps, DKFZ plain, DKFZ ResEnc M, all out-of-fold. No ResEnc L, no other k, no probabilities, no T2W stretch.
- Each voxel: if the two DKFZ networks give the same label (background included), take it; otherwise keep P0's raw label. Then D-019 and the strict scorer. Baseline: P0 after D-019.
- Check first: the maps must reproduce DKFZ's published predicted volumes in all 259 patients on our grid. If not, stop.

**Pass, all of these**
1. rare_score change: lower bound above 0 (paired patient bootstrap, 10,000 draws, seed 0).
2. Mean Dice in patients with the tissue: ET, CC and ED each fall by at most 0.01.
3. False-alarm patients: at most 20 ET, 43 CC and 29 ED, so none may rise.
4. NET, TC and WT Dice each fall by at most 0.005.

**What each outcome means**
- **Pass, and the average of the CC and ED changes in patients with the tissue has a lower bound above 0:** better segmentation, as a candidate.
- **Pass without that:** fewer false alarms only. Report it in those words.
- **Fail on any point:** the vote is closed, and so are extra P0 seeds for CC and ED. No second rule is tried.
- A pass changes neither P0 nor D-019 and starts no GPU run. It allows one repeat, with its own card, after the half-data verdict.

**Beyond this, nothing larger before the half-data verdict.** I agree with the proposer on that, and on having no good idea yet for patients who really have ED.

## Corrections to the proposal

| Proposal says | Correct |
|---|---|
| Vote k = 1: +0.011 [-0.001, +0.023]; k = 2: +0.004 [-0.015, +0.022] | +0.0141 [+0.0012, +0.0268]; +0.0103 [-0.0074, +0.0290] |
| "Both intervals include 0" | Only k = 2 |
| Perfect except specks: CC 0.86, ED 0.74 | CC 0.80, ED 0.66. A perfect model has no false alarms, so fewer patients are averaged |
| ET may gain a little from long training | No: +0.003 [-0.016, +0.021] against P0 without D-019 |
| ED: the same patients fail (16 of 22) | Among the 12 larger lesions, 6 of 12 |
| PeTu takes 1 to 2 GPU hours | Unknown; possibly about 4.5 with mirroring |

## How I got the numbers, and what I did not check
- I reran `cmp.py` and `curve.py` and recomputed the split separately. My Dice from P0's saved maps equals the scorecards for ET, CC and ED.
- My scripts are temporary: `/tmp/claude-1000/s/458763519572/scratchpad/crit.py` and `/tmp/claude-1000/s/458763519572/scratchpad/crit2.py`. I was asked to edit no other file, so copy them if the numbers are kept.
- Not checked: DKFZ's label maps themselves, PeTu's speed and mirroring setting in practice, the other web sources in the proposal, and overlap between Zurich and BraTS-PEDs patients.
