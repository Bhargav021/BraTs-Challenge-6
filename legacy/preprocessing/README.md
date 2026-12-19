# Legacy preprocessing (provenance only)

`src/data/preprocess.py` supersedes everything here (ADR-001, cache v2). Nothing may import these files.
Each file below wrote one legacy cache. Do not rerun them.

| File | Wrote | Status |
|---|---|---|
| `PreprocessingScans.py` (run on Windows as `spoof.py`) | cache A, `MyDrive/InputScans_Final` | Frozen. Needed to reproduce v18. |
| `Preprocessing-Scans.ipynb` (cell 34, MONAI path) | cache B, Kaggle `brats-dataset` | Retired. |
| `BraTS_OPtimizations.ipynb` (cell 5, torchio Nyul) | cache C, `processed_pt` | Retired. The notebook also holds old "Optimized - v1" training cells. |
| `nyul_standardization.py` | Nyul helper, imported by `PreprocessingScans.py` | Frozen with cache A. |

`PreprocessingScans.py` imports `nyul_standardization` from its own folder, so the pair still runs together from here.
The cache A, B and C layouts are in `/home/bhargav/BraTS2025/BraTS/docs/ADR-001-preprocessing-cache-v2.md`.
