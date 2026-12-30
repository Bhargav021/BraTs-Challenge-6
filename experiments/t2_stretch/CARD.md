# T2W contrast stretch at test time, all patients (written 2026-12-30, before the 259 were run)

Question: if T2W contrast is raised inside the tumour P0 predicts, does P0 name faint cysts better without doing harm elsewhere?

Change (stretch.py): the network and the outline stay P0's. T2W inside the predicted tumour is pushed away from the median of the voxels P0 calls
NET, one 128^3 window centred on the tumour is run with and without the edit, and only the difference is added to P0's saved answer.

Maths, with T = voxels P0 calls tumour (raw > 0), N = voxels P0 calls NET, m = median T2W over N:
- x' = min(m + 1.5 (x - m), largest T2W in the scan) for voxels in T; other voxels and channels are unchanged. N empty: x' = x.
- delta = log-softmax(net(x')) - log-softmax(net(x)) on classes ET, NET, CC, ED.
- name = argmax over ET, NET, CC, ED of (log p_saved + delta), inside T only. Voxels of T outside the window have delta = 0.
  p_saved is P0's out-of-fold map (fold network k for fold k patients). Post-processing is D-019 for both sides; the scorer is the strict one.

Rules (factor 1.5 is fixed; nothing is tuned or picked after scoring):
- All 259 patients, scored once: change against P0 with a paired case bootstrap of 1000, seed 0.
- The 209 patients outside the pilot are reported the same way. ED Dice change is reported separately with its interval.
- PASS needs all three: rare_score lower 95% bound above 0 on the 259; rare_score change above 0 on the 209; false-alarm cases at most
  ET 20, CC 45, ED 31 on the 259.
- If it passes: adopt, and test on top of the cut-fix step. If it fails: closed as a test-time fix; kept only as a training variation.

Already seen: a pilot (naming_diag/stretch.py) scored 50 of these patients. They are inside the 259, so the 259 result is not independent of it.
The pilot missed two of its three marks, over-sampled faint cysts (so its gain should be larger than the gain on everyone), and saw ED Dice fall
by 0.019 in 6 patients. It used one window without the saved map and clipped at the window's largest T2W; here the clip is the scan's.

Prediction: a small gain, rare_score about +0.003 to +0.005. The lower bound may well touch 0.

Limits: one window, so tumour far from its centre is left as P0 had it. The difference comes from a single window while p_saved is a blend of
several. NET is P0's own guess, so where P0 has NET wrong the median is wrong too. Same patients as earlier experiments: a pass is weaker than a
pass on new patients.
