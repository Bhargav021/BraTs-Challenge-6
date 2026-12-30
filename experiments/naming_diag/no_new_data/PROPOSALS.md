# Better CC and ED without new labelled patients (proposer, 2026-12-30)

All results here are exploratory, on the 259 P0 out-of-fold patients unless stated. No half-data file was opened and no network was trained or run.
"Dice" means strict global Dice per patient (voxel-wise), not the lesion-wise challenge score. P0's per-patient values come from `evaluate.py`; DKFZ's come from nnU-Net's own scorer.
The comparisons, the loss split and the vote results are my estimates built from those files.
"Has the tissue" means more than 10 true voxels: 86 patients for CC, 59 for ED. Intervals are 95% patient bootstraps.

## Are we looking at the wrong spot?

**Partly. Training length is not the missed spot. The part we under-reported is where the score is lost: much of the CC and ED loss is not poor outlines or names in patients with a real lesion.
I found no fix with good odds for the patients who do have CC or ED. The honest plan is one cheap CPU test, one small independent-model test, and no large GPU run before the half-data verdict.**

### 1. Training (seed 1): not the wrong spot for CC and ED
DKFZ publishes per-patient results of a default nnU-Net on the BraTS-PEDs 2024 training set, also out-of-fold
([model card](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-ped)). All 259 of our patients are in it. It trains for 1000 epochs of 250 updates, about 8 times P0's 29,952 updates, with the full default augmentation.

| Mean Dice in patients who have the tissue | P0 (72 epochs) | DKFZ plain (1000) | DKFZ ResEnc M (1000) | Plain minus P0 | Best of the three per patient (oracle) |
|---|---|---|---|---|---|
| ET (175) | 0.642 | 0.674 | 0.646 | +0.032 [+0.006, +0.058] | 0.708 |
| CC (86) | 0.393 | 0.325 | 0.318 | -0.068 [-0.119, -0.024] | 0.435 |
| ED (59) | 0.326 | 0.313 | 0.306 | -0.013 [-0.058, +0.033] | 0.398 |

- **The same patients fail.** P0 scores below 0.05 on 25 CC patients; both DKFZ networks also do on 24 of them. For ED it is 16 of 22.
- P0's own logs agree. Training loss still falls slowly (0.625 to 0.610 over the last 18 epochs), but patch validation loss is flat from about epoch 43 (0.474 to 0.488).
- Limits: DKFZ also differs in patch, sampling, preprocessing and folds, and has no D-019 clean-up. So this shows that the standard long recipe does not rescue CC or ED.
  It does not isolate training length, and it does not show that long training harms CC. ET may gain a little.
- 1000 epochs is the trainer's default. I confirmed it on the training plot of plain fold 0 only.

### 2. Measure (seed 3): this is where we should have looked harder
Every patient where the tissue is present or predicted counts in the strict Dice. Share of the lost Dice by type of patient (`P0F*/scorecard.json`):

| Type of patient | CC: patients | CC: share of loss | ED: patients | ED: share of loss |
|---|---|---|---|---|
| False alarm (no true voxel) | 43 | 37% | 29 | 29% |
| True lesion of 1 to 10 voxels, all score 0 | 21 | 18% | 31 | 31% |
| 11 to 400 voxels | 26 | 20% | 10 (all score 0) | 10% |
| More than 400 voxels | 60 | 26% | 49 | 30% |

- CC 0.225 and ED 0.161 therefore mix three problems. In patients with more than 400 voxels, Dice is about 0.51 for CC and 0.39 for ED.
- Even a model that is perfect everywhere except on the 1-to-10-voxel lesions would reach only 0.86 on CC and 0.74 on ED.
- This does not cancel the naming finding. Among patients with a real lesion, naming is still the main error.

### 3. Labels (seed 2): not the main limit for CC, unknown for ED
- In another pediatric study, two radiologists agreed on cysts with a median Dice of 0.72 (20 patients chosen for the test), and one radiologist with himself or herself 0.80
  ([Piffer et al.](https://arxiv.org/pdf/2507.22152), PDF text read). Other hospital, other tumour mix, but P0's 0.39 is far below that.
- I found no published reader agreement for pediatric edema as its own label. ED label noise stays unmeasured.

## Ideas, ranked

### 1. Let independently trained networks vote on whether the tissue is there
- **Failing spot:** false alarms, 37% of the CC loss and 29% of the ED loss. Networks share their misses but not their false alarms: of P0's 43 CC false-alarm patients only 12 are shared by both DKFZ networks; for ED 6 of 29.
- **Already measured, from the per-patient files:** keep P0's tissue only if at least k of the two DKFZ networks also predict it.

| Rule | rare_score | Change | CC / ED false alarms | Patients with the tissue who lose all of it (CC / ED) |
|---|---|---|---|---|
| P0 | 0.2772 | | 43 / 29 | |
| k = 1 | 0.2881 | +0.011 [-0.001, +0.023] | 18 / 15 | 13 / 6 |
| k = 2 | 0.2814 | +0.004 [-0.015, +0.022] | 12 / 6 | 24 / 11 |

- **Read this soberly.** Both intervals include 0, and I tried both rules on the scored patients. With k = 1, Dice in patients who have the tissue falls: CC 0.393 to about 0.348, ED 0.326 to about 0.313.
  By our own rule (FINDINGS, reader checklist) this is fewer false alarms, not better segmentation. The table drops the tissue without renaming its voxels, so NET changes are not counted.
- **Why it is not closed:** the closed gates used P0's own volume or features. Averaging two networks was tested on 39 patients only, and with probabilities, not votes.
- **Cheapest test that could kill it (CPU, no GPU):** download the DKFZ label maps (about 15 KB per patient) and score one rule, fixed beforehand: each voxel takes the label at least two of the three networks give, otherwise P0's; then D-019.
  Drop it if the rare_score lower bound is not above 0, or if CC or ED Dice in patients who have the tissue falls by more than 0.01. Run it after the current laptop job.
- **GPU:** 0 h for the test. Our own version would need two more P0 seeds, about 38 h (P0 took 3.7 to 3.8 h of training per fold).
- **Expected gain (estimate):** rare_score 0 to +0.02, nearly all from false alarms. The oracle column above caps the gain from picking the best network per patient at +0.04 CC and +0.07 ED; a vote will get much less.
- **Noise risk:** low; nothing is fitted. A pass is still a pass on patients we have looked at many times.
- **Licence:** the DKFZ weights are CC BY-NC 4.0, so research use only.

### 2. Ask a cyst model that learned from other children
- **Failing spot:** cysts that P0 and both DKFZ networks miss. All three learned from the same patients, so they cannot supply a missing kind of cyst.
- **What exists:** [PeTu](https://github.com/BrainLesion/PeTu), an nnU-Net trained on 121 children from Zurich (174 in the study, 52 with a cyst), skull kept, labels ET, CC and "T2-bright".
  Weights are public under [CC BY 4.0](https://zenodo.org/records/14864230), 2.8 GB. The paper says BraTS-PEDs was not used. It has **no edema label**, so it cannot help ED against NET.
- **Why it is not closed:** every closed CC fix reused our own patients. This brings knowledge from other patients without giving us new scans.
- **Kill test:** run it once, unchanged, on the 259 patients. Fit P0's CC-against-NET margin with and without PeTu's cyst probability, on other folds.
  Stop if the held-out AUC gain has a lower bound at or below 0, or if it recovers fewer than 5 of the 25 failed CC patients.
- **GPU:** roughly 1 to 2 h of inference (estimate from P0's 8 s per patient; PeTu not timed). Only if it passes: fine-tune from its weights with P0's data, which needs its own card.
- **Expected gain:** small. Its own cyst Dice is poor (mean 0.26, median 0), only 14 of its training patients had high-grade or midline glioma, and its authors ask for scans that are not defaced while ours are. I give it about 15% to pass.
- **Noise risk:** low for the test, because its labels come from other readers. That is also a weakness: their cyst rule may differ from ours.
- **Not verified:** that no Zurich patient is also in the international DIPG registry part of BraTS-PEDs. Ask the authors before any claim.

### 3. Report the loss in three parts from now on
- **Failing spot:** one CC or ED number hides which problem a change touched.
- **Change:** beside the frozen strict score, always print (a) false-alarm patients, (b) Dice in patients with more than 10 voxels, (c) Dice in patients with more than 400 voxels. The scorer and the decision rule stay as they are.
- **Why it is not closed:** the pieces are in FINDINGS, but no card requires them together. It would have shown at once that idea 1 trims false alarms and loses real cysts.
- **Kill test:** none needed. **GPU:** 0 h. **Expected gain:** no score; it prevents wrong conclusions. **Noise risk:** none.

### 4. Only after the half-data verdict: the pretrained encoder that is already built (arm E)
- **Failing spot:** features that do not carry over to new patients (B0 on trained patients against P0 unseen: ED 0.61 to 0.33, CC 0.64 to 0.41).
- **Why it is not closed:** parked unrun (D-027), not refuted. It is the only built option that adds outside scans without labels.
- **Against it:** our literature note expects +0.01 to +0.02 with a range of -0.02 to +0.04, below the +0.037 to +0.05 the five-fold test can detect. DKFZ's larger networks do not beat its plain one on CC or ED.
- **Kill test:** the half-data verdict. If it is FLAT, drop arm E: more variety of patients is then not the lever. There is no valid cheap proxy.
- **GPU:** more than P0's 19 h, because the network is larger; not timed. **Noise risk:** medium; compare trained-on with unseen Dice, and stop if only the first rises.

## Update: the T2W contrast stretch at test time failed its card
- **Result** (`experiments/t2_stretch/RESULTS.md`): rare_score +0.0080 [+0.0014, +0.0150], but 46 CC false-alarm patients against a limit of 45. A narrow miss is still a fail.
- **It weakens the contrast idea more than the narrow miss suggests.** It was meant to name faint cysts, yet CC Dice in the 209 patients outside the pilot stayed at 0.181. The rare_score gain has no explanation yet.
- **Training with contrast changes (seeds 1 and 6) stays open but is not promoted.** P0 varies gamma with one value for all four images and never changes the contrast of T2W alone.
  The default nnU-Net recipe does vary contrast per image, and the DKFZ networks are no better on CC or ED. That is a hint, not proof: its change covers the whole patch, not the tumour against its own NET.
  A test-time failure also does not prove that training with it would fail.
- **What would reopen it (CPU, saved files only):** find where the +0.0080 comes from. If it comes from better Dice in patients who have the tissue, spread over many patients, write a card. If it comes from a few patients or from false alarms, close it.
- **Do not combine the stretch with the vote of idea 1 on these 259 patients.** The vote would probably hide the extra false alarms, but both were seen on the same patients, so a pass would mean little.
- The ranking does not change.

## Recommendation
1. Freeze the voxel-vote rule of idea 1 on a short card and run it on CPU when the laptop is free.
2. If the user agrees to 1 to 2 GPU hours, run the PeTu test.
3. Spend nothing larger before the half-data verdict. **For ED in patients who really have it, I have no idea with good odds.**

## Dropped, one line each
- **Longer training, stronger standard augmentation:** the 1000-epoch default recipe is no better on CC or ED (table 1).
- **Averaging more seeds to find missed CC or ED:** the networks miss the same patients; correlation of patient Dice between P0 and DKFZ is 0.73 to 0.84.
- **Soft or either-name border labels:** the critic's CPU test gave no support and about 7% odds; I found nothing new to raise that.
- **Self-training on the 91 unlabelled scans:** the terms look fine for the public copy ([TCIA](https://www.cancerimagingarchive.net/collection/brats-peds/), CC BY 4.0; challenge rules not checked), but P0 would teach its own confident errors.
  Teams score about 0 on ED there, which suggests that the set holds almost no ED. The one BraTS gain I found is +1.5 points, on ET ([search summary only](https://arxiv.org/abs/2609.02600)).
- **Self-supervised pretraining on those 91 scans:** far fewer scans than the encoder of idea 4 has already seen.
- **Public scans with cyst and edema labels, skull kept:** I found none beyond BraTS-PEDs. Adult sets are skull-stripped and have no separate cyst label. The Zurich scans are on request only.
- **The 35 post-treatment patients of 2026:** labelled, but the user says this release is not available to us.
- **The pediatric model from the CBTN group ([paper](https://arxiv.org/abs/2401.08404)):** CBTN also supplies 116 BraTS-PEDs patients and the group's pipeline drafted our labels, so a test on our patients would be flattered.
- **Synthetic contrast or scanner look:** I found no cyst or edema result, and a stroke study lost about 9 Dice points on familiar data ([search summary only](https://discovery.ucl.ac.uk/10212935/1/2025-014.pdf)).
- **T2W contrast variation during training (added after `experiments/t2_stretch/RESULTS.md`):** still untested, but not worth GPU hours now. See the update below.

## How the new numbers were made
- Loss split and vote: per-patient `f1_ckpt`, `global_dice`, `global_nsd` in `experiments/probes3/runs/P0F*/scorecard.json`; the script reproduces P0's rare_score of 0.2772.
- DKFZ: `fold_*/validation/summary.json` of the plain and ResEnc M variants. True volumes match ours except in 5 patients for ET and 2 for CC.
- The scripts are in a temporary folder and will not survive a clean-up: `/tmp/claude-1000/s/782365771010/scratchpad/cmp.py`, `/tmp/claude-1000/s/782365771010/scratchpad/loss_split.py` and `/tmp/claude-1000/s/782365771010/scratchpad/curve.py`.
  I was told to write only this file; the maintainer should copy them if the numbers are kept.
