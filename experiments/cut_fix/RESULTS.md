# Small cut fix, ET and CC names only: FAIL (run 2026-12-30, numbers from run.log)

Card and script frozen before the run (CARD.sha256). D-019 stays and the topic closes.

| 259 patients | ckpt | rare | ET Dice | NET Dice | CC Dice | false alarms ET / CC / ED |
|---|---|---|---|---|---|---|
| P0 as is | 0.4897 | 0.2772 | 0.535 | 0.787 | 0.225 | 20 / 43 / 29 |
| cross-fitted pick (primary) | 0.4915 | 0.2808 | 0.541 | 0.786 | 0.229 | 15 / 43 / 29 |

- rare_score change +0.0036, 95% [-0.0011, +0.0080]; checkpoint score change +0.0018, 95% [-0.0006, +0.0041].
- Per fold rare change: +0.0077, +0.0057, +0.0038, +0.0006, -0.0012.
- Picks per fold (ET shift, CC weight): (-1.5, 4) in four folds, (-1.5, 0) in fold 3. 135 of 259 patients have a brightness rule.
- Part 1 fails: the lower bound is not above 0. The false-alarm limits were met.

Fixed settings, descriptive only (rare / CC Dice): (-1.5, 0) 0.2815 / 0.226; (0, 4) 0.2794 / 0.234; (-1.5, 4) 0.2831 / 0.235.

Second network (R1, 39 patients, frozen (-1.5, 4), 22 with a brightness rule): rare 0.2718 to 0.2761 (+0.0043), checkpoint +0.0020,
CC Dice 0.106 to 0.117, false alarms 2 / 9 / 3 to 1 / 9 / 3. Part 2 passes. These are not new patients.

## Notes added after review (nothing rescored; card and script unchanged)

- "ED untouched" is not exact. The ET shift takes the argmax again over classes 1-4, so at shift -1.5, 3,767 of the 129,390 voxels that leave ET
  become ED (44 of 259 patients, before post-processing). Existing ED voxels are not renamed. The effect on the score was not measured separately;
  ED Dice (0.161) and ED false alarms (29) do not change at the printed precision. Count: et_to_ed_count.py (run from the repo root).
- The setting values (-1.5 and 4) were the best of their axes in the exploratory run on the same 259 patients. This favours a pass, so the FAIL
  stands.
- Part 2 is not independent: the frozen pair was chosen using, among others, the P0 scores of these same 39 patients.
- Correction to the card: the earlier run (naming_diag/bundle.log) scored the ET shift and the CC weight on their own as well, not only together
  with the ED shift.
