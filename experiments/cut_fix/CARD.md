# Small cut fix, ET and CC names only (written 2026-12-30, before this script scored anything)

Question: does a small renaming rule for ET and CC inside P0's predicted tumour raise rare_score without adding false alarms?

Change (`rename` in cut_fix.py): the outline stays P0's and ED stays untouched in the rule. The ET log-probability is shifted by 0 or -1.5 and the
tumour voxels are named again. Voxels named NET or CC with |CC - NET log margin| < 5 then get margin + w * clip((x - midpoint) . direction, -10, 10),
with x the four normalised sequences and w in {0, 4}. Direction and midpoint are one shared rule: the mean of the per-patient rules that
naming_diag/c_full.py fitted on confident seeds (c_rules.json). A patient without 20 confident CC and 20 confident NET voxels gets no brightness
rule, so its NET/CC names are those of the ET shift alone.

Data: 259 P0 out-of-fold maps. Second network: the 39 R1 maps (B0 lineage, probes2). These are a second network, not new patients.
Post-processing is D-019 everywhere and the scorer is the strict one.

Rules:
- Primary: for each cv5 fold, take the one of the four (ET shift, w) pairs with the best rare_score on the other four folds and apply it to the
  fifth; pool the 259. The shared rule for fold k uses only patients outside fold k. Change against P0, case bootstrap of 1000, seed 0.
- The four fixed settings are printed for description only.
- Frozen setting: the pair picked by most folds (tie: the first of (0,0), (-1.5,0), (0,4), (-1.5,4)). On R1 the baseline is R1's own labels, the
  CC-seed check and brightness come from R1's maps, and the direction and midpoint are the same shared P0 rule from outside the patient's fold.
- Part 1 passes if the 95% lower bound of the rare_score change is above 0 and false-alarm cases are at most ET 20, CC 43, ED 29.
- Part 2 passes if the rare_score change on the 39 is not below 0.
- PASS needs both. Otherwise D-019 stays and this topic closes.

Already seen: these settings were scored on these 259 patients in an exploratory run (naming_diag/bundle.log), together with an ED shift that is
dropped here. The choice of grid is informed by that run, so a pass is weaker than a pass on new patients.

Prediction: a small gain (rare_score about +0.005) with the lower bound close to 0; I expect part 1 to be near the edge.
