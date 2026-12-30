# ED and ET offsets: veto on R1, both kept (run 2026-12-30, numbers from veto.log)

Card and script frozen before the run (CARD.sha256). The half-data check (`half`) has not been run.

| R1, 39 patients | ckpt | rare | ET Dice | ED Dice | false alarms ET / CC / ED |
|---|---|---|---|---|---|
| R1 as is | 0.5113 | 0.2718 | 0.495 | 0.191 | 2 / 9 / 3 |
| ED +1.5 | 0.5136 | 0.2768 | 0.495 | 0.200 | 2 / 9 / 3 |
| ET -1.5 | 0.5128 | 0.2752 | 0.503 | 0.191 | 1 / 9 / 3 |

- ED +1.5: rare_score change +0.00503, checkpoint score change +0.00233: KEEP.
- ET -1.5: rare_score change +0.00340, checkpoint score change +0.00152: KEEP.

This is a second network, not new patients, and no interval: KEEP only means "not worse here". The veto is a weak test (see the card).

Correction (2026-12-30): the card's P0 figure for ET -1.5 (+0.0042) let ET voxels become ED, so the frozen rule's gain on P0 was not measured (card note).
