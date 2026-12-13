# Post-Run Evaluation Pipeline (`/evaluate-run`) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One agent-runnable command, `/evaluate-run <run_dir>`, runs after any training run. It scores the best checkpoint with the official BraTS-PEDs metrics. It then maps the scorecard and the training logs to named shortcomings, each with code areas to inspect and a next experiment.

**Architecture:** There are three stages, each with one file. (1) `src/infer.py` (torch) writes per-case predictions, ground truth, and soft-probability stats as `.npz`. (2) `src/metrics/evaluate.py` (numpy/scipy only) does lesion-wise scoring that follows the BraTS reference and writes `scorecard.json` and `scorecard.md`. (3) `src/diagnose.py` (stdlib only) parses `metrics_*.jsonl` and `train*.log`, runs a fixed rule catalogue over the logs and the scorecard, and writes `diagnosis.md` and `findings.json`. A skill puts the three stages in order. `docs/EVAL-PLAYBOOK.md` documents the mapping from metrics to logs.

**Tech stack:** Python 3.12 (uv venv `.venv-eval`), numpy, scipy, torch-cpu (infer only), scikit-learn and tqdm (Bratsv18 imports them), pytest.

**Spec:** this file (Context + Design below). On execution, copy it to `docs/superpowers/plans/2026-12-13-post-run-eval-pipeline.md`.

---

## Context

You ran v18 (`codebase/Bratsv18.py`, run `v18_l4_calib_r1`). Then you fixed the metric code. You want three things: (a) check whether the metrics are used correctly; (b) a repeatable, documented post-run evaluation that an agent can run; (c) metrics tied to training-log signals, so each shortcoming points to a place in the code.

Facts found during this review (cavecrew investigators + reviewer; evidence is in the run files):

- **The logs came from older code.** The run used committed `HEAD:Bratsv18.py`, which has Dice smoothed with +1e-5, a weighted CombScore of 0.2·WT+0.2·TC+0.2·CC+0.15·ET+0.10·NET+0.15·ED, and HD95 on 5 volumes. Your fixes exist only in `codebase/Bratsv18.py` (mtime 2026-12-11 22:46, after the run). Proof: the jsonl rows have no `full_val_ran` key. The logged numbers therefore follow the old metric definitions.
- **Logs on disk cover epochs 1–8.** You said training actually died at ep12. These ep1–8 logs become the **test fixtures**.
- **The fixed code still differs from the BraTS reference** (BraTS-2023-Metrics `metrics.py`, PED entry: dilation 3, volume threshold 50 mm³):
  - No GT dilation. GT components are never merged.
  - No 50 mm³ lesion threshold.
  - Cases where both GT and prediction are empty return -1 and are *excluded*. The reference scores them Dice=1. In pediatric data ET, CC and ED are often absent, so this changes the means a lot.
  - HD95 drops missed and FP cases instead of applying the 374 penalty.
  - Patch-level validation uses spacing (1,1,1) on 128³ crops that cut through lesions.
  - `validate_hd95` silently skips cases that throw an exception.
- **🔴 Gating formula** (`logits_to_probs`, `codebase/Bratsv18.py:1239`): `bg = 1 − wt_p·(1−cls_bg)`. A foreground class wins only if `wt_p·(1+cls_c−cls_bg) > 1`, so no voxel with `wt_p ≤ 0.5` can ever be foreground. The training loss is ungated, so training and inference disagree. Gating applies only at inference, so its cost can be **measured on the existing checkpoint without retraining** (set `B.WT_CONDITIONAL_GATING=False`).

### What the v18 logs already show (ep1–8; these become the fixture expectations)

| # | Symptom | Log / metric evidence | Bucket | Search here | Next test |
|---|---|---|---|---|---|
| L03 | ET, CC and ED are never predicted | `c1/c3/c4_dice` stay at 3.1e-07 / 1.08e-06 / 1.59e-06 in all 8 epochs. In the ep5 prob maps, ch1/3/4 max is 0.10–0.18 and argmax only ever gives {0,2}. Only NET is learned, so WT ≈ TC ≈ NET. | LOSS, ARCH | `DualHeadSegLoss._cls_loss_one_scale`, `CLS_CE_WEIGHTS`, `ImprovedBraTSDataset._sample` (ED is never a rare target; NET is), `logits_to_probs` | Soft signal (S07): is it never committed, or below threshold? Then ablate sampler and loss. |
| L04 | Floor gate passes with zero rare-class Dice | `floor_ok=true` every epoch. The check is `> 0`, and eps-smoothed values pass. | EVAL | `floor_ok` | Set floor to ≥0.01; select checkpoints by official scorecard only |
| L06 | HD95 is stale | `hd95_wt=5.7405` in ep5–8 with `hd95_seconds=0` (carried forward) | EVAL | `metric_row` writer, `last_hd95` | Write null when not run |
| L07 | fp16 overflow | `[GRAD-GUARD] gn=INF` in ep3 and ep5 | OPTIM | `_run_optimizer_step`, autocast | Try bf16 autocast |
| L08 | Gradient spikes | 7 non-INF skips (gn 11–24.6 against EMA ~2–3) | OPTIM | LR 1e-3 after warmup, `GRAD_CLIP` | LR sweep |
| L09/L10 | Checkpoint bloat and epoch overhead | ckpt 3285→17026 MB. Overhead (epoch − train − val) went from 125 s to 668 s (44% of ep8). | INFRA | `hnm_state` in `save_checkpoint` (HEAD: pools of 200/100 entries, ~23 MB each). Inert in fixed code. | Confirm on next run |
| L01 | Run death went undetected | `status_v18.json` still says "running"; the log ends at ep9 batch 1 | INFRA | `_write_status` (no heartbeat) | — |
| L11 | Dead aux losses | All aux terms are 0 with `AuxScale=1.00` | INFRA | hardcoded zeros in `train_epoch` | Remove the log noise |
| L12 | WT recall swings | Post-warmup `wt_recall` ranges 0.697–0.873; precision moves the opposite way | ARCH, POSTPROC | gating, argmax | Gated vs ungated A/B (S08) |
| L13 | Small lesions fail | ep8 SizeDice small 0.141, med 0.187, large 0.852 | LESION | sampler, `MIN_COMPONENT_VOXELS=50`, patch/stride | S05 detection rate by size |
| L14 | Patch metrics are biased | ep5: full-volume WT 0.807 vs patch WT 0.733 | EVAL | `validate` (patches) | Official scorecard only |
| L15 | Val loss diverges | ep5: val_loss +8.3% while seg_loss falls | OPTIM | — | Watch |
| L16 | Features do not separate | ep6: ET–CC centroid cosine 0.866; decoder PCA is ~1-D (BG vs tumor) | ARCH | `cls_refine`/`d1`. ReLU makes cosine read high, so treat as a weak signal. | — |
| L02 | Logs and code disagree | No `full_val_ran` key | EVAL | — | Stamp a git sha in the log |
| S06* | Label noise suspected | Val crops have CC components of 1–3 voxels and ED components of 1 voxel | DATA | `PreprocessingScans.py` label resampling | Label audit over all 258 cases |

Buckets: **EVAL** (eval integrity: fix first, everything else depends on it), **DATA**, **LOSS** (class balance and sampling), **ARCH**, **OPTIM**, **LESION** (lesion-level detection and post-processing), **INFRA**.

## Design (decisions)

- Scorer at `src/metrics/evaluate.py` (your pick; satisfies CLAUDE rule 4 / D-001). It is the only source of reported numbers. Bratsv18's in-training metrics become fast proxies.
- First target: the best `best_brats_v18.pt` that exists (your pick). Record `ckpt['epoch']` in the scorecard. Trigger: `/evaluate-run` skill. `check-run` suggests it when a run has finished or crashed (your pick).
- **My call:** inference runs on **local CPU by default** through the rclone mount `~/gdrive` (`InputScans_Final` has 265 files). Reason: Colab needs a human `drivemount` click (D-007), which blocks delegating to an agent. `--device cuda` stays available for Colab. Cost: CPU time per volume is unmeasured. Task 5 measures it on one case first.
- **My call:** no TTA in evaluation (recorded in meta). Score `pred_post` (Bratsv18 `postprocess` output) by default.
- **My call:** NSD tolerance 1.0 mm, applied per lesion with the same matching as Dice. 2025 tolerance and threshold are unconfirmed and logged in OPEN-QUESTIONS.
- Out of scope (logged as v19 follow-ups, not built here): fixing Bratsv18's in-training metrics or gating; having Bratsv18 import from `src/metrics`.

## Global Constraints

- Labels: 1=ET, 2=NET, 3=CC, 4=ED. Regions: `{"ET":(1,),"NET":(2,),"CC":(3,),"ED":(4,),"TC":(1,2,3),"WT":(1,2,3,4)}`.
- Reference conventions (from BraTS-2023-Metrics `metrics.py`, PED entry): GT dilation `generate_binary_structure(3,2)` with `iterations=3`; 26-connectivity; lesion threshold `vol_mm3 > 50` (≤50 dropped); HD95 penalty `374`; score = Σ lesion dice / (n_gt_kept + n_fp).
- Empty cases: both empty gives dice=1, nsd=1, hd95=0. GT empty with prediction present gives 0, 0, 374. A missed lesion gives 0, 0, 374. All GT lesions ≤ threshold and no FP gives 1, 1, 0.
- No skull-stripping. Patient-level `splits_v18.json` used as-is, never regenerated.
- No silent case drops. Every failure goes into `meta.json` `failed: [{id, error}]`.
- Never write into the source run dir. All outputs go to `experiments/<run_id>/eval/`.
- Git: branch `eval-pipeline` first. Always commit with a pathspec (`git commit -m … -- <paths>`), because the index holds unrelated staged deletions (`Bratsv17.py`, `Bratsv18.py`).

## Review Focus

1. A predicted component that overlaps two GT lesions: the reference allows many-to-one and counts it as TP for both. Pin this with a test (Task 1).
2. Anisotropic or missing spacing: the threshold is in mm³, not voxels. Missing spacing falls back to (1,1,1) and is flagged `spacing_default=true` (Tasks 1, 2).
3. A case that fails to load or infer: it is recorded and the run continues. The scorecard shows `n_failed` (Task 2).
4. A run dir with only `train.log` (crashed at ep1) or no jsonl: diagnose still produces a report (Task 3).
5. A region absent in every val case: scorecard reports `n_gt_present=0`, and S01 must not fire (Task 3).

---

### Task 1: Official lesion-wise scorer

**Files:**
- Create: `src/metrics/evaluate.py`, `tests/test_evaluate.py`, `.gitignore` (`.venv-eval/`, `experiments/*/eval/preds/`)

**Interfaces:**
- Produces:
  - `REGIONS: dict[str, tuple[int, ...]]`
  - `lesion_scores(gt: np.ndarray, pred: np.ndarray, spacing: tuple[float,float,float], dil_iter: int = 3, min_vol_mm3: float = 50.0, nsd_tol_mm: float = 1.0) -> dict`. Keys: `dice, nsd, hd95, n_gt, n_tp, n_fn, n_fp, n_gt_tiny, lesions: list[{vol_mm3, dice, nsd, hd95, detected}]`. Inputs are bool masks.
  - `score_case(gt_labels: np.ndarray, pred_labels: np.ndarray, spacing) -> dict[str, dict]`, one entry per region.
  - `score_run(pred_dir: Path, pred_key: str = "pred_post") -> dict`. Schema: `{meta, conventions, regions: {R: {dice_mean, dice_median, nsd_mean, nsd_median, hd95_mean, n_cases, n_gt_present, n_both_empty, n_empty_gt_fp, n_tp, n_fn, n_fp, n_gt_lesions, n_gt_tiny, small_detect_rate, worst5}}, cases: {id: {R: {...}, soft: {...}}}}`.
  - `render_md(scorecard: dict) -> str`.
  - CLI: `python -m src.metrics.evaluate --pred-dir D --out-dir O [--pred-key pred_post|pred_raw]`. Writes `O/scorecard.json` and `O/scorecard.md`.
  - `small_detect_rate` = detected / total over kept GT lesions with `vol_mm3 < 1000`.

- [ ] **Step 1: Env.** `uv venv -p 3.12 .venv-eval && uv pip install --python .venv-eval numpy scipy pytest`. Expected: `.venv-eval/bin/python -c "import scipy"` exits 0.
- [ ] **Step 2: Write failing tests** in `tests/test_evaluate.py`, using hand-built 40³ volumes at spacing (1,1,1) unless stated:
  - `test_perfect_match`: one 5³ cube, pred == gt. Expect `dice==1, nsd==1, hd95==0, n_tp==1`.
  - `test_complete_miss`: pred empty. Expect `dice==0, hd95==374, n_fn==1`.
  - `test_one_of_two_found`: two cubes 20 voxels apart, pred has one. Expect `dice==0.5`.
  - `test_fp_component_halves_score`: perfect match plus a far FP cube. Expect `dice==0.5, n_fp==1`.
  - `test_both_empty_scores_one`: expect `dice==1, nsd==1, hd95==0`.
  - `test_gt_empty_pred_present`: expect `dice==0, hd95==374`.
  - `test_tiny_gt_lesion_ignored`: a 3³ cube (27 mm³ ≤ 50) missed, nothing else. Expect `dice==1, n_gt==0, n_gt_tiny==1`.
  - `test_threshold_uses_mm3`: a 3×3×4 = 36-voxel cube at spacing (2,1,1) = 72 mm³ is kept. Expect `n_gt==1`.
  - `test_dilation_merges_close_gt`: two cubes with a 2-voxel gap. Expect `n_gt==1`.
  - `test_one_pred_spans_two_gt`: two cubes 8 voxels apart (not merged, since the gap is > 2·3), plus one pred slab covering both. Expect `n_tp==2, n_fp==0`.
  - `test_shift_one_voxel`: 10³ cube shifted by 1 voxel. Expect `0.85 < dice < 0.95` and `nsd==1.0` at 1 mm.
  - `test_regions_from_labels`: labels {1,2,3,4}. TC mask equals `isin(1,2,3)` and WT mask equals `>0`.
  - `test_score_run_counts_failed_and_empty`: tmp dir with 2 npz files plus `meta.json` `failed:[{id:"X"}]`. Expect `meta.n_failed==1`, `regions.ED.n_gt_present` correct, and `worst5` sorted ascending.
- [ ] **Step 3:** `.venv-eval/bin/pytest tests/test_evaluate.py -q`. Expect: FAIL with ImportError.
- [ ] **Step 4: Implement.** Use `scipy.ndimage.label(structure=ones(3,3,3))` for 26-connectivity and `binary_dilation(structure=generate_binary_structure(3,2), iterations=dil_iter)`. GT lesions are the original GT components grouped by dilated component. A predicted component matches a GT lesion if it overlaps that lesion's dilated ROI. Lesion Dice compares the union of matched components with the undilated GT lesion. HD95 and NSD use `distance_transform_edt(sampling=spacing)` on surfaces, cropped to the lesion bbox plus a margin. `conventions` is copied from Global Constraints and includes `"source": "BraTS-2023-Metrics metrics.py PED; 2025 unconfirmed"`.
- [ ] **Step 5:** `.venv-eval/bin/pytest tests/test_evaluate.py -q`. Expect: all pass.
- [ ] **Step 6:** `git switch -c eval-pipeline && git add src/metrics/evaluate.py tests/test_evaluate.py .gitignore && git commit -m "feat(eval): official lesion-wise scorer" -- src/metrics/evaluate.py tests/test_evaluate.py .gitignore`

### Task 2: Prediction writer

**Files:**
- Create: `src/infer.py`, `tests/test_infer.py`

**Interfaces:**
- Consumes: `codebase/Bratsv18.py` via `sys.path` insert and `import Bratsv18 as B`. Uses `B.UNet3D`, `B.nnunet_normalization`, `B._extract_spacing`, `B.sliding_window_inference(model, img, patch_size=B.PATCH_SIZE, overlap=0.5, device=dev, use_tta=False)`, `B.postprocess(pm.unsqueeze(0), already_probs=True)`, and `B.WT_CONDITIONAL_GATING`.
- Produces:
  - CLI: `python -m src.infer --ckpt P --splits S --data-dir D --out-dir O [--device cpu|cuda] [--no-gate] [--limit N] [--labels-only --split train|val|all]`.
  - Per-case `O/<case>.npz` (savez_compressed) with: `pred_raw` (uint8, argmax), `pred_post` (uint8), `gt` (uint8), `spacing` (float32[3]), `spacing_default` (bool), `soft_mean_in_gt` (float32[4], mean p_c over GT==c, NaN if absent), `soft_max` (float32[4]).
  - `O/meta.json`: `{ckpt, ckpt_epoch, ckpt_combined_score, git_sha, script_sha256, gate, tta: false, device, n_ok, failed: [{id, error}], sec_per_case}`.
  - `--labels-only` writes `O/label_audit.json`: `{id: {voxels: [n1..n4], comp_sizes: {"1": [...], ...}}}`. No model is loaded.
- Model load: `ck = torch.load(P, map_location=dev)`, then `sd = ck.get("model", ck)` and `load_state_dict(sd, strict=True)`. A strict-load failure aborts the whole run, because it means the architecture drifted.

- [ ] **Step 1: Env.** `uv pip install --python .venv-eval torch --index-url https://download.pytorch.org/whl/cpu && uv pip install --python .venv-eval scikit-learn tqdm`. Expected: `.venv-eval/bin/python -c "import sys; sys.path.insert(0,'codebase'); import Bratsv18"` exits 0.
- [ ] **Step 2: Write failing tests** in `tests/test_infer.py` (`pytest.importorskip("torch")`). Build fake `.pt` files `{image: randn(5,48,48,40).half(), label: zeros with a 10³ cube of 2 and a 4³ cube of 1}` and a random-init `B.UNet3D` ckpt `{model, epoch: 3, combined_score: 0.1}`.
  - `test_writes_npz_and_meta`: every npz key/dtype listed above; `gt` equals label; `meta.ckpt_epoch==3`; `meta.n_ok==2`.
  - `test_failed_case_recorded`: one corrupt `.pt`. Expect `meta.failed[0].id` set, other cases still written, exit code 0.
  - `test_no_gate_flag_sets_global`: with `--no-gate`, `meta.gate=="none"` and `B.WT_CONDITIONAL_GATING is False` during the run.
  - `test_labels_only_skips_model`: no `--ckpt`. `label_audit.json` component sizes equal `[1000]` for class 2 and `[64]` for class 1.
- [ ] **Step 3:** `.venv-eval/bin/pytest tests/test_infer.py -q`. Expect: FAIL.
- [ ] **Step 4: Implement** `main(argv: list[str] | None = None) -> int` in `src/infer.py`. Wrap each case in try/except; append failures to `failed`. Print one progress line per case, e.g. `[infer] 3/39 BraTS-PED-00013-000 12.4s`.
- [ ] **Step 5:** `.venv-eval/bin/pytest tests/test_infer.py tests/test_evaluate.py -q`. Expect: all pass.
- [ ] **Step 6:** commit with pathspec `-- src/infer.py tests/test_infer.py`.

### Task 3: Log parser, rule catalogue, diagnosis report

**Files:**
- Create: `src/diagnose.py`, `tests/test_diagnose.py`, `tests/fixtures/v18_ep8/` (copy `metrics_v18.jsonl`, `train.log`, `train_resume.log`, `status_v18.json` from `~/gdrive/brats_runs/v18_l4_calib_r1/`), `tests/fixtures/scorecard_synth.json` (hand-written, 3 cases)

**Interfaces:**
- Consumes: the scorecard schema from Task 1.
- Produces:
  - `load_run(run_dir: Path) -> dict`. Keys:
    - `rows` (jsonl dicts)
    - `epochs: {n: {grad_inf, grad_spike, ckpt_mb, aux: {...}, aux_scale, size_dice: {small, med, large}, embed: {(a,b): cos}, full_wt}}`, merged from all `train*.log`, ordered by file mtime, later file wins
    - `last_log: {epoch, batch}`
    - `status`
  - `Finding = dict(id: str, bucket: str, severity: "high"|"med"|"low", title: str, evidence: list[str], search: list[str], next: str)`.
  - `RULES: list[Callable[[dict, dict | None], Finding | None]]`, where `(run, scorecard)` is the argument pair.
  - `diagnose(run_dir, scorecard=None, scorecard_nogate=None, now=None) -> list[Finding]`
  - `render_md(run, scorecard, findings) -> str`
  - CLI: `python -m src.diagnose --run-dir R --out-dir O [--scorecard J] [--scorecard-nogate J2]`. Writes `diagnosis.md` and `findings.json`.
- Rule thresholds (exact):
  - L01: a log batch line exists for an epoch beyond the last jsonl epoch, OR status is "running" and `now − updated_at > 2·max(epoch_seconds)`.
  - L02: no row has the key `full_val_ran`.
  - L03: `max_epochs(cK_dice) < 1e-3`, checked for K in 1..4 separately.
  - L04: some row has `floor_ok` true and `min(c1_dice, c3_dice) < 1e-3`.
  - L06: ≥2 consecutive rows with equal `hd95_wt ≠ -1` and `hd95_seconds == 0`.
  - L07: total `grad_inf ≥ 1`.
  - L08: total `grad_spike ≥ 3`.
  - L09: `ckpt_mb[last]/ckpt_mb[first] > 2` or `> 1000`.
  - L10: last row `(epoch_s − train_s − val_s − hd95_s)/epoch_s > 0.3`.
  - L11: all aux values are 0 and `aux_scale > 0`.
  - L12: `range(wt_recall)` over epochs > warmup(=3) is `> 0.15`.
  - L13: last `size_dice.large − size_dice.small > 0.5`.
  - L14: `|full_wt − raw_wt| > 0.05` on any epoch with a full-vol block.
  - L15: a post-warmup epoch where val_loss rises > 5% while seg_loss falls.
  - L16: last embed cos(ET, CC) > 0.8.
  - S01: region with `n_gt_present > 0` and `dice_mean < 0.05`.
  - S02: `n_fn > 2·n_fp`.
  - S03: `n_fp > 2·n_fn`.
  - S04: `n_empty_gt_fp ≥ 1`.
  - S05: `small_detect_rate < 0.5`.
  - S06: `n_gt_tiny/(n_gt_lesions + n_gt_tiny) > 0.3`.
  - S07: per class, mean over cases of `soft_mean_in_gt`: `< 0.2` gives "never committed (structural: loss/sampling/capacity)"; 0.2–0.5 gives "sub-threshold (train longer / calibration)".
  - S08: no-gate `dice_mean` − gated `dice_mean` > 0.02 for any region.
  - S09: WT `dice_mean − nsd_mean > 0.15`.
  - Each rule's `search` uses the symbol names from the Context table.

- [ ] **Step 1: Copy fixtures** (`cp` the 4 files). Hand-write `scorecard_synth.json`:
  - ET: dice 0.0, n_gt_present 2, n_fn 5, n_fp 0
  - CC: n_gt_present 0
  - WT: dice 0.80, nsd 0.60, n_fp 9, n_fn 2
  - ED: n_empty_gt_fp 1
  - `soft_mean_in_gt` ET 0.07
- [ ] **Step 2: Write failing tests:**
  - `test_parse_fixture_epochs`: `len(rows)==8`; `ckpt_mb` by epoch `== [3285.4, 7043.6, 10214.5, 12445.9, 13737.7, 15147.0, 16438.9, 17026.1]`; Σgrad_inf==2; Σgrad_spike==7; `last_log=={"epoch":9,"batch":1}`; `epochs[8].size_dice=={"small":0.141,"med":0.187,"large":0.852}`; `epochs[5].full_wt==0.8067`; `epochs[6].embed[("ET(=1)","CC(=3)")]==0.866`.
  - `test_log_rules_fire_on_fixture`: fired IDs ⊇ {L01, L02, L03:ET, L03:CC, L03:ED, L04, L06, L07, L08, L09, L10, L11, L12, L13, L14, L15, L16}, and L03:NET did not fire.
  - `test_scorecard_rules`: with the synth scorecard, the fired set contains S01:ET, S02:ET, S03:WT, S04:ED, S07:ET("never committed"), S09; S01:CC did not fire.
  - `test_gating_rule`: no-gate copy with WT +0.05 fires S08.
  - `test_minimal_run_dir`: dir with `train.log` only. `diagnose` returns a list without raising, and `render_md` contains "no metrics jsonl".
  - `test_report_sections`: md contains `## Run integrity`, `## Official scorecard`, `## Findings by bucket`, and each finding's `search` symbols.
- [ ] **Step 3:** run tests. Expect: FAIL.
- [ ] **Step 4: Implement** with regex over log lines (patterns are the exact log strings shown in the Context evidence, e.g. `\[GRAD-GUARD\] ep(\d+): gn=(INF|[\d.]+)`, `\[ckpt-local\] ep=(\d+)\s+([\d.]+) MB`, `^\[train\] ep=(\d+)/\d+ batch=(\d+)/`). Report order: verdict line, then Run integrity, then Official scorecard (from `render_md` of Task 1, if given), then Findings grouped EVAL → DATA → LOSS → ARCH → OPTIM → LESION → INFRA, high severity first.
- [ ] **Step 5:** run all three test files. Expect: pass.
- [ ] **Step 6:** commit with pathspec `-- src/diagnose.py tests/test_diagnose.py tests/fixtures`.

### Task 4: Skill, playbook, agent and doc wiring

**Files:**
- Create: `.claude/skills/evaluate-run/SKILL.md`, `docs/EVAL-PLAYBOOK.md`
- Modify: `.claude/agents/eval-postproc.md` (point to the three CLIs; `scorecard.md` comes from Task 1), `.claude/skills/check-run/SKILL.md` (on finished/crashed, suggest `/evaluate-run <run_dir>` and do not auto-run), `configs/paths.yaml` (`local.data_root: /home/bhargav/gdrive/InputScans_Final`, `local.drive_runs: /home/bhargav/gdrive/brats_runs`, `read_channel: both`, comment that this is an rclone FUSE mount), `docs/DECISIONS.md` (D-009: scorer conventions; Bratsv18 in-training metrics are proxies; CPU-default eval), `docs/OPEN-QUESTIONS.md` (2025 NSD tolerance and threshold unconfirmed; where the ep12 artifacts are; v19 follow-ups: gating bg formula, both-empty=-1, floor `> 0`, ED not a rare target, label-noise audit result; Reading for me: BraTS lesion-wise metric write-up, Nikolov et al. 2021 on surface Dice/NSD, nnU-Net class-imbalance handling).

**SKILL.md contract** (`argument-hint: <run_dir> [--device cpu|cuda]`). Steps run in order:
1. **Ingest.** Check that the run dir has a best ckpt, `metrics_*.jsonl`, `train*.log` and `splits_*.json`. If a Colab session is alive, pull the definitive log first (check-run pattern). `run_id` = run dir basename. `out = experiments/<run_id>/eval/`.
2. **Timing probe.** Run `src.infer --limit 1`. Report sec/case and projected total before continuing.
3. **Predict.** Run `src.infer` on the val split (gated), then again with `--no-gate` into `preds_nogate/`.
4. **Label audit.** Run `src.infer --labels-only --split all`.
5. **Score.** Run `src.metrics.evaluate` on both pred dirs.
6. **Diagnose.** Run `src.diagnose` with both scorecards.
7. **Critic.** Dispatch the `critic` agent on `scorecard.md` + `diagnosis.md`. CRITICAL findings block the report.
8. **Report back.** Verdict, scorecard table, top 3 findings with search areas, and paths. Offer `scribe` to update PROGRESS.

Rules: never quote a number that is not in `scorecard.json`; never edit the source run dir.

**EVAL-PLAYBOOK.md:**
- Bucket definitions.
- The full rule catalogue: ID → metric(s) → training-log signal → bucket → search symbols → next experiment. This is the Context table generalized; the S rules are added.
- How to read S07 (soft signal) against S01. This is what separates an undertrained model from a structural one.
- Scorer conventions and their source.

- [ ] **Step 1:** write the files above. Spot-check: `grep -c "^| [LS][0-9]" docs/EVAL-PLAYBOOK.md` is ≥ 25 (16 L rules, the L03 split, and 9 S rules).
- [ ] **Step 2:** commit with pathspec for the touched files.

### Task 5: First real run on v18 (end-to-end verification)

- [ ] **Step 1:** ask the user where the ep12 artifacts are. If they are unavailable, use `~/gdrive/brats_runs/v18_l4_calib_r1/best_brats_v18.pt`.
- [ ] **Step 2:** run `/evaluate-run ~/gdrive/brats_runs/v18_l4_calib_r1` locally. Timing probe first. If the projected total is > 3 h, stop and ask whether to use Colab (`--device cuda`, which needs the user's `! colab drivemount`).
- [ ] **Step 3:** expected outcome (a hypothesis, to be checked): ET, CC and ED are S01/S07 "never committed". `meta.n_failed == 0`. `n_ok == 39`.
- [ ] **Step 4:** commit `experiments/v18_l4_calib_r1/eval/{scorecard.json,scorecard.md,diagnosis.md,findings.json,meta.json,label_audit.json}` (preds are gitignored).

## Verification

- `.venv-eval/bin/pytest tests/test_evaluate.py tests/test_infer.py tests/test_diagnose.py -q` passes. The existing `tests/test_bratsv18.py` is untouched (it is already broken: it imports root `Bratsv18.py`, which is staged-deleted; noted in OPEN-QUESTIONS).
- Fixture diagnosis reproduces every row of the Context table.

## Execution

User's choice: **auto mode + superpowers:executing-plans** (inline, task by task, no pause between tasks unless blocked). Write code under **ponytail** rules: minimal, stdlib/scipy first, no speculative abstractions. After each task, dispatch **`caveman:cavecrew-reviewer`** on that task's diff against this plan's task text (interfaces, exact thresholds, tests). Fix 🔴/🟡 findings before moving to the next task. Run one final reviewer pass on the whole branch after Task 4. Task 5 (the real run) stops only at its stated gates: the ep12 artifact location and a projected time over 3 h.
- The Task 5 scorecard has 6 regions × {dice, nsd} plus `n_failed`, and `diagnosis.md` names search symbols that exist (`grep -n` each against `codebase/Bratsv18.py`).
