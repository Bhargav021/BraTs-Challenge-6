# T2W contrast stretch at test time: FAIL (run 2026-12-30, numbers from score.log)

Card and scripts frozen before the run (CARD.sha256). The fix closes as a test-time step, as the card says. D-019 and P0 stay as they are.

| | ckpt | rare | CC Dice | ED Dice | false alarms ET / CC / ED |
|---|---|---|---|---|---|
| P0, 259 patients | 0.4897 | 0.2772 | 0.225 | 0.161 | 20 / 43 / 29 |
| stretched, 259 patients | 0.4932 | 0.2852 | 0.229 | 0.170 | 18 / 46 / 31 |
| P0, 209 not in the pilot | 0.4812 | 0.2552 | 0.181 | 0.141 | 18 / 33 / 26 |
| stretched, 209 not in the pilot | 0.4842 | 0.2622 | 0.181 | 0.151 | 17 / 36 / 28 |

- Rule 1, met: rare_score change on the 259 +0.0080, 95% [+0.0014, +0.0150].
- Rule 2, met: rare_score change on the 209 above 0, +0.0071 [-0.0001, +0.0150].
- Rule 3, **not met**: CC false-alarm cases 46, limit 45. ET 18 (limit 20) and ED 31 (limit 31) are inside.
- ED Dice change +0.0083 [-0.0018, +0.0209]. The drop seen in 6 pilot patients did not repeat.
- Per fold rare change: +0.0114, +0.0040, +0.0086, +0.0187, -0.0007.

Reading:
- It misses by one patient. The limit was fixed before the run, so it is a fail, and the limit is not moved.
- The idea behind it is not supported either. It was meant to name faint cysts, but CC Dice did not change in the patients outside the pilot
  (0.181 and 0.181), and three more patients without a cyst get one. Why rare_score rises was not studied.
- This is the largest rare_score change of the fixes tried on P0's saved maps, on patients used in many earlier tests, so it is likely too kind.
- The card leaves one use open: the same contrast change as a variation during training. That needs GPU hours and its own card.
