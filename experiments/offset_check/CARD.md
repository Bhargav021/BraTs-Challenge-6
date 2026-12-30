# ED and ET offsets, one frozen check on other networks (written 2026-12-30, before offset_check.py scored anything)

Question: do two fixed renaming offsets that raised rare_score on P0 also raise it on other networks?

Change (`offset` in offset_check.py): inside the tumour a network already predicts (raw > 0), add a fixed number to one tissue's log-probability
and name the voxels again. Voxels outside never change. Nothing is tuned here.
- ED +1.5: any tumour voxel may become ED.
- ET -1.5: a voxel called ET may become NET or CC, never ED. Other voxels keep their name.
The two are judged separately and never combined. Post-processing is D-019 and the scorer is the strict one.

Why these two: on P0 (259 patients) ED +1.5 gave rare_score +0.0054 [+0.0008, +0.0110] with 30 false-alarm cases, and ET -1.5 gave +0.0042
[+0.0008, +0.0079]. **Both values were chosen after looking at the same 259 patients. Three patients carry most of the ED gain.**

Rules:
- Veto, now: the 39 maps of the second network R1. Baseline = R1's own labels after D-019. A candidate whose rare_score change is below 0 is
  dropped (DROP), otherwise kept (KEEP).
- Check, later: the five half-data networks HF0..HF4, 259 patients, only after all five are complete and officially scored (score.sh). Baseline =
  each network's own labels. Paired case bootstrap, 10,000 draws, seed 0, 97.5% interval (two candidates, so stricter than 95%).
- PASS for a candidate: the lower end of the rare_score change is above 0, and the false-alarm cases of that tissue are at most baseline + 2.
  Otherwise FAIL. A dropped candidate is not judged.
- After this, no more ED cuts, gates or size rules are tried on these 259 maps.

Prediction: about 50% chance of a pass for each candidate, gain about +0.003 to +0.005 rare_score if it passes. This does not solve ED.

Limits:
- The veto is a weak test: on P0's own maps these 39 patients already showed +0.0122 rare_score for ED +1.5, and only 7 of them have ED.
- The half-data networks trained on half the patients, so a FAIL is weaker evidence than a PASS.
- These are new networks, not new patients. A PASS says nothing about patients outside the 259.

## Note added 2026-12-30, after the veto and before any half-data result

- Correction: the P0 figure quoted above for ET -1.5 (+0.0042 [+0.0008, +0.0079]) was measured with a rule that let ET voxels become ED
  (experiments/naming_diag/scale_oracle.py:40, so_fit.log). The frozen rule forbids that, so its own gain on P0 was not measured. The veto figure
  on 39 patients (+0.0034) is for the frozen rule.
- Procedure for `half`: run it only after experiments/half_data/score.sh has printed its verdict (experiments/half_data/results.json exists).
  First check both hash files: `sha256sum -c CARD.sha256` in experiments/offset_check/, and `sha256sum -c experiments/offset_check/DEPS.sha256`
  from the repo root. Then pipe the run through `tee experiments/offset_check/half.log`.
- Hashes: CARD.md before this note was 8f6164df1c3aface45d81e2916eb743f4216c0fae1515782fd62c622841af188. offset_check.py is unchanged. CARD.sha256 was recomputed.
