# Debate brief: better CC and ED without new labelled patients (2026-12-30)

The user has no extra labelled data and asks whether we have been looking for the fix in the wrong place.

Read first: `/home/bhargav/BraTS2025/BraTS/docs/MAP.md` and `FINDINGS.md` (settled results, do not re-propose them), `src/models/CONTEXT.md` sections 3 to 9,
`experiments/naming_diag/ed/CRITIQUE-ED.md`, `experiments/half_data/CARD.md`.

## Facts that frame the question
- P0 (plain nnU-Net recipe, 72 epochs, 259 out-of-fold patients): strict Dice ET .535, NET .787, CC .225, ED .161.
- B0 scores ED Dice 0.61 on patients it trained on; P0 scores 0.33 on the same patients unseen. CC 0.64 against 0.41. Different networks; fits label noise or rare signs.
- "More patients would help" is a guess. The half-data study tests it; folds 0 to 2 are trained, 3 and 4 wait for quota. Nobody may open `experiments/half_data/runs/`.
- 20 of 59 ED patients score 0; 10 of the lowest 22 have at most 400 ED voxels.
- The cache holds 93 scans outside our folds. Most are official validation scans; the terms of use are unchecked.
- Closed: cuts, gates, piece rules, brightness ratios, frequency bands, relabelling from own voxels, small add-on networks, naming loss, cyst transplant, presence head, hard-case sampling.

## Seeds from the maintainer (attack or replace them)
1. Wrong spot A, training: is 72 epochs, batch 2 and this augmentation simply an undertrained or under-regularised recipe for rare tissues? Longer training, stronger augmentation, deep ensembles.
2. Wrong spot B, target: hard labels on an ED/NET border that is partly opinion. Soft or smoothed labels at that border, noise-robust loss.
3. Wrong spot C, measure: how much of the CC and ED loss is reachable at all, given tiny lesions, the D-019 400-voxel rule and one reader?
4. Unlabelled scans: self-supervised pretraining or self-training on what we already hold, if the terms allow it.
5. Public data we have not searched for: pediatric or adult sets with cyst or edema labels, not skull-stripped, with a licence that allows it.
6. Synthetic patients: changing contrast or scanner look (not transplanting tissue).

## Rules
- Labels are noisy and there is no reader: every trained idea needs a check that it does not learn annotation noise.
- No skull-stripped training data, patient-level folds, nothing chosen on scored patients, P0's code hash unchanged.
- GPU is about 30 h a week on Kaggle and is the user's decision. Laptop: another job is running, so no heavy computing; reading files and small log checks only.
- Do not edit or delete existing files, do not commit. Write only your own file in this folder. Never put project or user details in a web query.
- Each idea: which failing spot it addresses and the evidence for it, why it is not already closed, cheapest test that could kill it (CPU first), GPU hours, expected gain with a reason, noise risk.
- Say plainly if the honest answer is "nothing before the half-data verdict". Cite web sources with links, and mark what you did not verify.
