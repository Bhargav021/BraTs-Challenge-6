# Rebuttal (proposer, 2026-12-29)
[M] = measured, script named. [E] = my estimate. New check: `reb_1.py` (stored samples, at most 500 voxels per patient and tissue, exploratory).
It was cut off by its 100 s limit, over the one-minute rule. The CC part finished; for ED only the first arm did.

## Verdicts
| Point | Answer | Why |
|---|---|---|
| S3, raw T2W beats the network | **Concede** | Grouped by contrast, not by failure, the network wins (0.949 against 0.864). S3 no longer supports A, C or D. |
| S1, no common offset for CC | **Concede the caveat** | The probability floor can flatten the slope. "Likely", not shown. |
| A | **Concede** | My edit draws the label outline, so a pass proves little. Use the label-free test and clip after the edit. A trains ranking, and ranking is not the main fault in low-contrast patients. A is no longer my bet. |
| A as a relative of arm C | **Contest in part** | Both rewrite contrast, but A adds no cyst volume, and over-calling was arm C's visible failure (2.07x true volume, ledger). The prior is low, not as low as -0.061 suggests. |
| B | **Concede low priority; contest the new test** | "Dice falls when T2W is scaled" also happens in a healthy network that uses T2W. It can kill B, as mine could, but a pass is no support. |
| C | **Concede** | Another patient's rule gives +0.022 of the +0.027. "Each cyst gets its own rule" is not shown. The four-arm test is right. |
| D | **Concede** | The AUC half of my gate was already nearly passed, by a result with a null score. Reopen only on the shift test. |
| E | **Concede** | My own check had the opposite sign. |
| F | **Concede** | My averaging argument was wrong: averaged probabilities are bounded. The shift test decides. |
| G | **Concede the reason** | A global offset does not test a training loss. It stays dropped because the spread the loss asks for is small. |

## "Ranked well, cut wrongly": true, but two limits
1. It covers part of the misses. By the critic's count, 10 of 25 missed patients have AUC of at least 0.90. The other 15 also have a ranking fault.
2. A good order does not mean that the right level can be found without the label. I tested whether it can be read from the patient's own margins [M, `reb_1.py`].
   Same tree model, cross-fitted by fold, CC voxel Dice in 76 patients, P0 = 0.483 with 40 false-alarm cases:

| Inputs | Dice | Against the plain model | False-alarm cases |
|---|---|---|---|
| Plain: margins and raw brightness | 0.517 | reference | 87 |
| Plus the patient's margin quantiles (his level) | 0.459 | -0.058 [-0.100, -0.021] | 42 |
| Plus margins and brightness rescaled inside the patient | 0.498 | -0.019 [-0.039, -0.001] | 82 |
| Rescaled values only (level removed) | 0.492 | -0.025 [-0.069, +0.017] | 147 |

   The plain model is not a gain either: +0.033 [-0.002, +0.071] over P0, with twice the false alarms.
   So telling the model the patient's level did not help, and removing the level kept Dice but gave 147 false-alarm cases. **The level also carries "this patient has no cyst".**
   Limits: a small tree model, few voxels, one learner. It is evidence, not proof.

This removes one idea I had planned: a second network that reads the first network's margin map to reset the level. I do not propose it.

## One new idea (not two)
### H. Swap the tumour's feature level between patients (training only)
- **Code point:** `src/models/plain_unet.py`, `forward`, on the output x of the second-to-last decoder stage, before the last `up`. Needs the label, which `forward(x, lbl)` already accepts but ignores; the trainer must pass it.
- **Maths:** inside the true tumour, per channel k: h' = m_j + (s_j / s_i) * (h - m_i). Patient i is the current one, j a donor; m is the plain mean of the per-tissue means, s the spread, both over the tissues present.
  s is positive, so the order of voxels in each channel stays and only the level changes. The label stays, so the last stage must name by order and local contrast.
  Averaging per tissue first stops the amount of cyst from leaking into m. Donors must have the same set of tissues. With batch 1 per GPU, donor values come from a small stored bank.
- **InstanceNorm does not undo it:** the norm removes a shift of the whole patch, not a shift of the tumour alone.
- **Why not closed:** output cuts (A8, A10, A11, S5) act after training; arms B and C changed the loss or the amount of cyst; the T check added input channels. None varied the level inside the network.
- **Prediction [E]:** rare_score 0 to +0.015, below what five folds can detect. Chance of a clear gain: about 10%.
- **Kill test, CPU, no new forward pass:** wait until `layer_extract.py` finishes. In `dec1`, rescale each patient's features by m and s, computed WITHOUT labels: over the sampled tumour voxels, weighted back to true counts.
  Fit the same linear readout with and without rescaling, patients held out. Pass, both: CC balanced accuracy at one cross-fitted cut rises by at least 0.04 with a lower 95% bound above 0,
  and patients without cyst called positive do not increase. The stored features cover only patients with CC or ED, so the second part uses the ED-only patients and is weak.
- **Strongest objection:** the table above. At the output, removing the level more than tripled the false alarms. H may do the same inside the network. I expect the kill test to fail [E: 75%].

## Where this leaves the ranking
1. C, as the critic's four-arm test: small, cheap, and already running.
2. The label-free T2W stretch: the only live test-time change that alters the input. It is the critic's idea.
3. H, only through its free kill test. No GPU time before that.
A and B wait for the stretch result. D and F wait for the shift test. E and G are closed.

**My honest reading:** I have no training change that I would bet 19 GPU hours on today. The most useful next step is the critic's reader check:
if a radiologist does not call the 15 poorly ranked cysts "cyst", the CC ceiling is lower than +0.299 suggests, and no level or ranking fix will reach it.
