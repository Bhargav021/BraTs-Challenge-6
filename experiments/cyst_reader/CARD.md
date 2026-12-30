# Are the missed cysts really cysts? (written 2026-12-30, before any reader has answered)

Question: P0 names some labelled cyst (CC) voxels something else. When a radiologist looks at those cysts without
knowing the label or P0's answer, do they call them cysts?

One idea used here: recall (voxel-wise) is the share of a patient's true CC voxels that P0 also calls CC. Recall 0 means P0 missed
all of that patient's cyst; recall 0.9 means it found nine voxels in ten.

Design (make_sheet.py):
- Patients: the 259 P0 out-of-fold maps, names after D-019 post-processing. Eligible: more than 50 true CC voxels (78).
- Missed group: the 25 lowest recall (0.000 to 0.161). Found group: the 25 highest (0.646 to 0.985). Ties by case id.
- One page per case: T2W, T1C, T1N and FLAIR of the axial slice with most true CC, whole head and 60 x 60 mm, each
  windowed to the 1st to 99th percentile of the head. A small open cross marks the true CC voxel deepest inside the
  cyst on that slice. No outline, no id, group, score or volume. Random order, seed 0.
- Files: sheet.pdf (send this alone), answers.csv (the reader fills it), key/key.csv (not sent). The sheet and the key
  hold patient images and ids, so they stay off GitHub.

Reading rule (fixed now): "label opinion limits CC" if fewer than half of the missed ones are called cyst (12 or fewer
of 25) AND most found ones are called cyst, meaning at least 70% (18 or more of 25). Unsure counts as not called cyst;
the number of unsure answers in each group is also reported alone. A blank answer means the reading is not finished.

What each outcome means (check in this order, so exactly one applies):
1. Found group first. Fewer than 18 of 25 called cyst: the reader also doubts the cysts P0 gets right, so the sheet
   cannot separate the groups. Nothing is concluded and the CC target stays.
2. Then the missed group. 12 or fewer of 25 called cyst: the rule is met. A reader does not see cysts where P0 missed
   them, but does where P0 found them. We lower the CC target and skip the CC part of Task 5.
3. Otherwise (13 or more missed ones called cyst): these are cysts a person can see and P0 does not. The rule is not
   met and CC stays in Task 5.

When sending the sheet, tell the reader to zoom in; the yellow cross is thin. The sheet is 50 MB, so send it by file
transfer, not e-mail.

Limits:
- One reader and one slice per patient, judged at one spot. A radiologist would normally scroll.
- All 50 spots are labelled cyst, so a reader who says "cyst" to everything cannot be told from a perfect one.
- A difference between the groups may also come from faintness: the missed cysts may be real but harder to see.
- The groups also differ in cyst size. Medians, missed against found: true CC voxels per patient 1362 against 3345,
  CC voxels on the shown slice 140 against 267, depth of the marked voxel inside the cyst on that slice 4.0 against 5.8
  voxels. So "not cyst" or "unsure" may come from size alone.
- There is no result until a radiologist answers. No answer has been filled in or assumed.
