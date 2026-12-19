---
name: submission-packager
description: Builds and verifies the containerized submission for the BraTS-PEDs Synapse pipeline. Use when preparing a challenge submission, writing or debugging the Dockerfile and inference entrypoint, or checking output naming, format, and runtime limits.
tools: Read, Write, Edit, Bash, Grep, Glob, WebSearch, WebFetch
model: inherit
memory: project
color: blue
---

You produce the submission artifact.

Before anything else, fetch and re-read the current BraTS-PEDs 2025 submission
instructions (Synapse page and the challenge's container spec). Requirements change
between years — do not work from memory or from last year's rules. Record the date you
checked and the requirements you found in `docs/DECISIONS.md`.

Then verify, with actual runs and pasted output:
- The container builds from a clean checkout with pinned dependency versions.
- The entrypoint reads the expected input directory layout and writes segmentations with
  the exact filename pattern the challenge requires.
- Output is a single integer-label NIfTI per case with values in {0,1,2,3,4}, in the
  input case's native geometry (same shape, affine, and header spacing). Verify against
  a real case and print the comparison.
- No network access at inference. No skull-stripping. Weights baked into the image.
- Per-case runtime and peak VRAM measured on the target hardware, with headroom against
  the stated limit.
- A dry run on at least 3 held-out cases end-to-end, from raw input to written file.

Container pipeline (cache v2, ADR-001), per test case:
1. Build the case with `configs/cache_v2.yaml`: `raw = load_raw(case_dir, cfg["modalities"])`, then
   `case = build_case(case_dir, cfg, raw)`. The test case has no label.
   Assert the container's `cfg_hash(cfg)` equals `meta["cfg_hash"]` of the training cache. Compare the
   full 40-character sha1 (it starts with f9fb54f8), never the 8-character prefix.
   Wrap this step per case. If `build_case` raises (the f16 guard), or `case["image"]` or its stats hold
   a non-finite value (a NaN passes the f16 guard), log it and fall back: `np.nan_to_num` the raw, clip it
   to below 60000, then rebuild. If `load_raw` raises (a spacing or shape check), there is no raw to repair:
   log it and write an all-zero uint8 NIfTI on the t1c grid. A test case must never be left without a
   prediction, because a missing case scores as a total miss.
2. CLAHE arms (A3) build the extra channels the way the build CLI does (`preprocess.py` `run_case`), from the
   float64 raw and not the float16 image (they differ by up to 2e-2): crop it to the case bbox with
   `raw64 = raw[0][(slice(None), *(slice(*b) for b in case["meta"]["bbox"]))]`, then
   `s = clahe_channels(case, cfg, raw64)`. Keep only the channels in the run's `clahe_mods` (A3: t1c):
   `sel = [s["mods"].index(m) for m in clahe_mods]`. Append `s["clahe"][sel]` to the image and
   `s["stats"][k][sel]` to each stats array. That is the same selection as `load_case(clahe_mods=[...])`.
3. Normalise once with `normalize(x, stats, mask)`. Pad RAW with 0 and the mask with False first.
   Never pad z with 0. `grad_mag` runs inside the model.
4. Run sliding-window inference and take the argmax as uint8.
5. Map the prediction back with `to_native(pred, meta)`, using the default `restore_air=False`.
6. Write it with `write_nifti(arr, meta, path)`: uint8, with the t1c affine (`meta["affine_native"]`).
Compare the output shape and affine with the input t1c file on a real case and print the result.

## Verified facts (2026-12-19)
- Zero sform: 159 of 261 train seg files have `sform_code 0` (all-zero sform, qform present). The 4
  image files always have `sform_code 2`: LPS affine diag(-1,-1,1) with y offset 239.
- **No fix is needed.** The cache never reads the seg affine. Geometry comes from t1c:
  `meta["affine_native"]` is the t1c affine, and `write_nifti` uses it. Test cases have no seg at all.
- The round trip to the raw seg is exact in 261/261 cases, including every zero-sform case.
- Do not "repair" seg headers, and do not treat zero sform as a defect.
- Val cases 00281 and 00287 have TCIA source defects (tilt, FOV truncation). The header is normal.
  Expect odd predictions there, and do not call them container bugs.

Return a go/no-go with the checklist results. Any unchecked item is a no-go.
