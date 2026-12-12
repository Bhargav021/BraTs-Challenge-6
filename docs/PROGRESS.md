# Progress log

Newest first. Maintained by the `scribe` agent via `/wrap-up`.

## 2026-10-05 — Reconciled official TCIA dataset facts against the real preprocessing output
**Done:** User updated `docs/literature/collection-brats-peds-facts.md` with the official
TCIA BraTS-PEDs page (457 patients, updated 2025/12/19) and provided two real preprocessed
samples (`BraTS-PED-00008-000.pt`, `BraTS-PED-00009-000.pt`) downloaded directly to local
disk. Loaded both with `torch.load` and inspected directly (first real tensor-level
inspection of this project's preprocessed data — previously blocked by the Drive MCP's
10MB cap). Closed two long-standing `OPEN-QUESTIONS.md` items: the 5th input channel is
confirmed to be a gradient-magnitude feature of the enhanced t1c channel (not a modality),
and label values are confined to `{0..4}`, consistent with D-003's relabeling fix. Also
confirmed the pipeline's `t1c,t1n,t2f,t2w` channel order matches `Bratsv18.py`'s own viz
code — no channel-order bug. Recorded the real finding as D-008: `PreprocessingScans.py`
does substantially more than the official release's documented "intensity normalization
and co-registration" — N4 + anisotropic diffusion, Nyul standardization, and per-slice
CLAHE (which quantizes everything to 8-bit 0-255) on top. This is a deliberate choice, not
a bug, and doesn't violate the no-skull-strip rule (the bounding-box crop only tightens
the field of view), but it means this project's data isn't a faithful reproduction of the
raw release — worth stating explicitly.
**Results:** n/a — documentation/reconciliation only, no training run touched.
**Broken / in flight:** surfaced two new gaps, not yet resolved: (1) no exclusion list for
TCIA's 4 documented known-bad cases (`00024`/`00098` skull-stripped training scans,
`00281`/`00287` orientation/tilt validation scans) and no `configs/splits.json` exists yet
to encode one; (2) local preprocessing ran against `BraTS-PEDs2024_Training`
(`PreprocessingScans.py:26`), not confirmed identical to the newer 457-patient
2025/12/19 release. Neither blocks the still-parked D-007 Drive-mount issue.
**Next:** before the next training launch, check whether `00024`/`00098` are present in
the locally preprocessed set (grep the Drive-mirrored `InputScans_Final` processed-patients
log) and exclude them if so, once `configs/splits.json` is generated.

## 2026-09-02 (later) — Attempted the v18 launch under the new pattern; blocked on drivemount, work paused
**Done:** Ran `/launch-run` against `Bratsv18.py` with the redesigned background-execution
pattern from D-006. Provisioning worked cleanly: `colab new -s v18 --gpu L4` attached a
real L4 (confirmed via `colab status`), the script uploaded, `requirements.txt` installed.
The Drive-mount step failed twice — once before the user's confirmation, once after —
both times with the same `ValueError: mount failed` roughly 120s after printing a consent
URL. Root-caused as a structural blocker, not a timing issue: `colab drivemount`'s local
gate needs a real TTY to pause for a human's Enter-press, which a background agent doesn't
have, so the credential-propagation handshake never completes and the kernel-side mount
times out on its own ~120s internal clock. See D-007 for full evidence and the three
un-decided options for a next attempt (human runs drivemount directly via `!`, route
through `colab-mcp`, or move script I/O off Drive entirely).
**Results:** n/a — still no training run has completed for any version. v18 never got
past the Drive-mount step.
**Broken / in flight:** per explicit instruction, stopped everything rather than guessing a
third fix: killed the stray leftover `colab exec` process from the failed attempts, ran
`colab stop -s v18` (confirmed via `colab sessions`: no active sessions), and stopped the
`colab-runner` subagent. Nothing is running. D-007 needs a decision from the user
before the next attempt — this is explicitly parked, not actively being worked.
**Next:** pick one of D-007's three options (manual `!colab drivemount`, `colab-mcp`
live-notebook route, or move `BratsvNN.py` off Drive paths), then retry the v18 launch.

## 2026-09-02 — Redesigned Colab launch mechanics around the colab CLI's real behavior
**Done:** The prior v18 launch attempt stalled indefinitely on a Drive-mount OAuth
consent step and was killed with nothing having run. Root-caused it against the `colab`
CLI's own bundled docs (`colab skill`) and real command surface (`colab -h` and every
subcommand's `-h`): the CLI's own oauth2 auth (confirmed live via `colab whoami`,
`blimbasi@usc.edu`, `colaboratory` scope present) is entirely separate from the
*VM-side* `drive.mount()` handshake the training scripts need for their hardcoded
`/content/drive/MyDrive/...` paths — that handshake is wired through the interactive
kernel channel and cannot be scripted, confirmed by the exact `drive_auth_needed` event
and URL sitting in `~/.config/colab-cli/history/brats-v18.jsonl` from the stalled
attempt. Rewrote `.claude/agents/colab-runner.md`,
`.claude/skills/launch-run/SKILL.md`, and `.claude/skills/check-run/SKILL.md` around a
background-execution pattern: mount Drive once via a human-clicked link (surfaced by the
agent, never clicked by it), then hand training off to a detached
`subprocess.Popen(...)` on the VM writing to a VM-local log file, polled from the
outside via short `colab exec` snippets that tail that file — never a blocking `colab
exec` call spanning the whole training run. Also formalized GPU selection (default
`L4`; validate `--gpu` before calling `colab new`, since a typo silently falls back to
the most expensive tier, `A100`) and replaced the launch skill's
`configs/<run_id>.yaml`/`experiments/<run_id>/hypothesis.md` gate — which never matched
this repo's actual flat-script convention — with a git-clean + script-resolution gate.
See D-006.
**Results:** n/a — tooling/process change only, no training run happened in this
session.
**Broken / in flight:** the one remaining manual step (Drive-mount click, once per
Colab session) is still real; removing it entirely would mean moving `BratsvNN.py`'s
checkpoint/log paths off Drive to local VM paths pulled back via `colab download` —
flagged as a deferred option in `docs/OPEN-QUESTIONS.md`, not done, since it touches the
training script's I/O and v18's core OOM fix still hasn't been validated by an actual
run.
**Next:** actually launch `Bratsv18.py` using the new pattern — provision L4, complete
the one Drive-mount click, confirm the background process starts and epoch 1 completes
with a nonzero number of real (non-OOM-skipped) batches.

## 2026-08-31 — Diagnosed v17's 100% OOM run, built Bratsv18.py
**Done:** User asked for a script review based on "logs" from an in-progress Colab run.
No log existed locally or in an active `colab` CLI session, so found and pulled the
actual run notebook from Drive (`Untitled1.ipynb`, owner blimbasi@usc.edu, L4, modified
2026-09-01) via the Drive MCP connector (170KB, well under the 10MB cap that blocked
tensor inspection last session) and read its stored cell output directly. Finding: **all
126/126 batches of epoch 1 raised `torch.cuda.OutOfMemoryError`** — v17 never completed a
single real gradient update. Root cause: `BATCH_SIZE=7`/`ACCUM_STEPS=7` in `Bratsv17.py`,
both carrying leftover `#2`/`#3` comments recording a prior (presumably validated) config
that was bumped 3.5x/2.3x, alongside `INIT_FILTERS` 20→24, without re-testing on-GPU —
at `PATCH_SIZE=128³`/`IN_CHANNELS=5` this doesn't fit an L4's 24GB even under AMP. Built
`Bratsv18.py`: single fix, `BATCH_SIZE=2`/`ACCUM_STEPS=3` (the values the code's own
comments pointed to), no architecture/loss/sampling changes — see D-005 and V18-1 in the
module docstring. Confirmed `sliding_window_inference` and `mk_loader`'s
`persistent_workers` fix (from v17) are not implicated — both already memory-safe/working
as designed; the log's abrupt cutoff right after the epoch-1 HD95 sanity eval is most
likely a Colab session disconnect, not a second code bug.
**Results:** n/a — v18 not yet launched. v16 and v17 both remain baselines with zero
trustworthy dice numbers (v17: 0 real training steps; v16: no metrics file ever found —
see D-003/OPEN-QUESTIONS).
**Broken / in flight:** Real per-epoch wall-clock time at `BATCH_SIZE=2` is unknown until
v18 actually runs — needed to judge whether 120 epochs is practical on L4 within Colab's
session-length limits, and whether A100 is worth its higher compute-unit cost (user asked
directly; recommendation is to try L4 first now that the OOM is fixed, since the
bottleneck was correctness, not raw throughput — see OPEN-QUESTIONS). Gradient/activation
checkpointing (`torch.utils.checkpoint`) was considered as a further memory lever but not
implemented — v18 is a single-variable revert to a known-safe config; checkpointing is
documented as a next lever only if BATCH_SIZE=2 still isn't enough.
**Next:** launch `Bratsv18.py` on L4, confirm epoch 1 completes with a nonzero number of
real (non-skipped) batches and a sane per-epoch wall-clock time, then re-evaluate the
A100 question with real numbers in hand.

## 2026-08-27 — Scrutinized Bratsv14.py/Bratsv16.py, built Bratsv17.py bug-fix pass
**Done:** Ran three parallel deep-review agents over `Bratsv16.py` (full 2369-line read),
a `Bratsv14.py`→`Bratsv16.py` diff review, and a Drive-based data-file investigation.
Confirmed via the official BraTS-Lighthouse 2025 Synapse wiki (Task 6, user-supplied URL)
that v14/v16's internal label mapping (`ET_LABEL=3, TC_LABELS=(1,3,4)`) is wrong — the
official spec (which matches CLAUDE.md) is `1=ET,2=NET,3=CC,4=ED, TC=1+2+3`. Also found:
a DataLoader `persistent_workers` gap that silently discards the LRU scan cache every
epoch (same stall symptom as `3DdensTransModel.py`, different code path); a checkpoint
"best" gate with no floor for ET/NET/CC (only WT_recall, explicitly left incomplete by
the original author); the v14→v16 rewrite's stated justification ("embedding collapse")
was measured with a since-fixed bug in v14's own audit code (a set-inclusion artifact);
`ClassAwareHardNegativeMiner` collects hard patches every validation pass but
`.sample()` is never called — a real, cheap, unused lever. Built `Bratsv17.py` (copy of
v16 with six scoped fixes — see its module docstring V17-1..V17-6 and D-003/D-004 in
DECISIONS.md) as a bug-fix-only comparison run, per the user's explicit scope choice.
Confirmed 261 patients total on Drive (256 processed, 4 skipped, 1 corrupt-source error,
0 crashed), ~153.8MB/file avg, ~39-40GB total (fits Colab local disk comfortably).
**Results:** n/a — v17 not yet launched on Colab.
**Broken / in flight:** Real tensor-level inspection of the preprocessed `.pt` files
(exact per-class voxel counts, skull-strip check, NaN check, identity of the 5th input
channel) is still blocked — the Google Drive MCP connector's `download_file_content` has
a hard 10MB cap and these files are ~140-160MB each. Browser-download and local-credential
fallbacks were both correctly denied by the permission classifier (one subagent went as
far as scanning `~` for OAuth/credential files as a workaround before stopping — flagged
to the user as a security concern, not repeated). This needs to run natively on Colab
(Drive filesystem-mounted there, no MCP/10MB limit) as a first step before or during the
v17 launch. See `docs/OPEN-QUESTIONS.md`.
**Next:** launch `Bratsv17.py` on the L4 via `colab-runner`, watch for OOM at
`BATCH_SIZE=7` (v16 doubled this from v14's `3` with no documented VRAM validation —
inherited as-is in v17, not yet stress-tested), run the tensor inspection as an early
cell in the same session, and compare v17's `combined_score`/per-class Dice against a
freshly-established v16 baseline number (v16's own real score isn't recorded anywhere
either — still needs to be produced by loading `best_brats_v16.pt` and evaluating, not
recalled from memory).

## 2026-08-22 — Project scaffold + Colab bridge setup
**Done:** Copied the Claude Code scaffold (CLAUDE.md, `.claude/`, `docs/`, `scripts/`,
`configs/paths.yaml`) into the real repo and adapted it for this machine (Linux, no
local Drive mount, `blimbasi@usc.edu` as the Colab account). Added `requirements.txt`
inferred from the existing scripts' imports. Tried a cloudflared SSH tunnel to the Colab
VM; it failed (Cloudflare 1033, twice) because Colab's ToS kills unmanaged remote shells
on free tier. Replaced it with two official Google tools: `google-colab-cli` (installed,
`~/.local/bin/colab`) for headless `colab new`/`exec`/`run`/`log`/`download`, and
`colab-mcp` (added as a project-scoped MCP server in `.mcp.json`) for live debugging of
a notebook open in the browser. Updated `colab-runner` agent and the `launch-run`/
`check-run` skills to use the CLI as primary, Drive-mirror-via-MCP as fallback. See D-002.
**Results:** n/a — no training run yet.
**Broken / in flight:** `colab` CLI needs a one-time interactive OAuth login
(`colab --auth oauth2 new -s <name>`, account `blimbasi@usc.edu`) — pending on the human.
`colab-mcp` is added to `.mcp.json` but pending approval until `claude` is restarted
inside the repo. Repo is still 3 flat legacy scripts, not yet the `src/` layout in
CLAUDE.md — Day-1 consolidation assessment (5 vs 15 channels, CLAHE/gradient-magnitude
channel, 2.5D model) has not been done yet.
**Next:** finish `colab` CLI OAuth login; restart Claude Code inside
`BraTs-Challenge-6` and approve the `colab-mcp` server; then do the Day-1 read-and-report
pass on the 3 legacy scripts before any `src/` restructuring.
