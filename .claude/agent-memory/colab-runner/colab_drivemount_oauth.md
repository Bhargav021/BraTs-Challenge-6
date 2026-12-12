---
name: colab-drivemount-oauth-flow
description: colab CLI's drivemount blocks on a one-time interactive Google OAuth consent link that only the human (blimbasi@usc.edu) can complete in a real browser
metadata:
  type: project
---

`colab drivemount -s <run>` runs `drive.mount()` inside the headless Colab kernel. On a
freshly provisioned VM/session this triggers a real interactive OAuth consent flow (not
a bug) — the CLI prints:

```
[colab] REQUIRED: Google Drive Authorization needed.
Please visit:
https://accounts.google.com/o/oauth2/v2/auth?...&login_hint=blimbasi%40usc.edu&...
Press Enter after you have granted access...
```

and the underlying process blocks/polls until the grant completes. This requires the
human to open that exact URL in their own browser, signed in as `blimbasi@usc.edu`
(the `drive_account` from `configs/paths.yaml`), and click Allow — no tool available to
this agent can complete that click. This is expected per-session behavior for headless
drivemount, not a hang or crash — do not treat it as a failed run, and do not kill the
session over it. Just surface the URL to the human and wait.

**Why**: `drive.mount()` in an interactive notebook UI shows a one-click popup because
the browser tab already carries the user's Google session; the CLI's automation path has
no notebook UI to show that popup in, so it falls back to a full OAuth redirect link.

**How to apply**: when a colab-runner task needs Drive access (training scripts that read
`/content/drive/MyDrive/...`), call `colab drivemount` early and, if it prints this
prompt, stop and relay the URL + login hint verbatim rather than guessing at a
workaround. Also see [[colab-cli-env-bugs]] — rule out the `jupyter-kernel-client`
AttributeError first, since that error can look superficially similar (both surface
during `colab drivemount`) but needs a completely different fix.

**Correction (confirmed 2026-09-01, colab-cli v0.6.0): a plain `colab exec` snippet
running `from google.colab import drive; drive.mount('/content/drive')` does NOT work
and does NOT emit a `drive_auth_needed` event** — it just hangs with zero output and
eventually raises a bare `TimeoutError: Timeout waiting for output` from
`jupyter_kernel_client`. Reading the colab-cli source
(`colab_cli/commands/automation.py`) confirms why: only the dedicated `colab drivemount`
command runs through `run_automation()`, which installs a special
`colab_request_hook` (`drivefs_hook`) that intercepts the kernel's `dfs_ephemeral`
auth request, prints the consent URL, and logs the `drive_auth_needed` event via
`state.history.log_event`. Plain `runtime.execute_code()` (what generic `colab exec`
uses) has no such hook, so the same `drive.mount()` code just sits waiting on a
`colab_request` message nothing will ever answer.

**Correct agent-safe procedure**: launch `colab drivemount -s <run_id>` with the Bash
tool's `run_in_background: true` (do NOT wait on it directly — after printing the URL
it calls `with open("/dev/tty") as tty: tty.readline()`, meant to be a blocking read
that only returns once a human types Enter on that TTY). Then, after a few seconds,
read the URL either from the background task's captured stdout or from
`colab log -s <run_id> -n 20` (look for the `drive_auth_needed` event). Relay that URL
verbatim to the human and stop.

**IMPORTANT CORRECTION (confirmed 2026-09-01, same session): the backgrounded
`tty.readline()` does NOT reliably block for a real human keypress in this sandboxed
agent environment.** On the first real end-to-end attempt, the backgrounded
`colab drivemount` process reported "completed" (via the harness's background-task
notification) only ~2 minutes after printing the URL — almost certainly before any
human had actually clicked the consent link, since the harness's background-task
notification is NOT the same thing as user confirmation and no such confirmation had
been given. Reading the captured output showed the process proceeded past the
`tty.readline()` (presumably got immediate EOF rather than a real keypress, since this
agent's backgrounded shell has no interactive controlling terminal a human can type
into) straight to the `dryrun=false` propagation POST, which failed because real Google
authorization hadn't happened yet, producing a kernel-side
`ValueError: mount failed` traceback. Do NOT treat a "background task completed"
notification for this command as evidence of success — always read the captured output
and look for the actual outcome (`[colab] Credentials propagated. Resuming mount...`
+ successful `drive.mount()` return vs. a `ValueError: mount failed` traceback).

**Retraction of "just re-run once confirmed" (tested 2026-09-01, same session,
confirmed with genuine user confirmation this time — still failed, twice):** after a
real user chat message confirmed the human had clicked "Allow" on the first URL, a
fresh `colab drivemount -s v18` was retried. It printed a **brand-new** consent URL
(different `state.token` nonce each invocation — the credentials are literally called
`dfs_ephemeral`, i.e. single-use/short-lived per request, NOT a persistent
account+VM-endpoint grant). That second attempt was also given genuine time (confirmed
via the CLI's own `colab log` timestamps: ~2 min 1 sec between the `drive_auth_needed`
and `automation_result` events, both attempts) and still failed with the same generic
`ValueError: mount failed` (no `extra_reason` text) on the *kernel* side.

**Root cause (best evidence so far):** the ~2-minute gap before failure exactly matches
`google.colab.drive.mount()`'s own kernel-side default `timeout_ms=120000` — i.e. the
kernel was patiently waiting its full internal timeout for a credentials-ready signal
that never arrived, then gave up on its own. This is consistent with the local CLI-side
`with open("/dev/tty") as tty: tty.readline()` step (in `automation.py`'s
`drivefs_hook`) **not actually blocking for real human input in this sandboxed agent
environment** — it likely reads EOF near-instantly regardless of whether a human has
clicked yet, which means the code falls through to the `dryrun=false` "Authorizing VM"
propagation POST *before* any real browser authorization can land, that POST fails (or
never succeeds), no `input_reply` is ever sent to the kernel, and the kernel just times
out ~2 minutes later on its own. In other words: **this is not a timing/budget problem
that a longer wait fixes** — a 3rd retry with more elapsed time would very likely fail
identically, because the local gating mechanism (`/dev/tty` read) that's supposed to
delay the propagation call until after a real click appears to be structurally broken
in this environment (no interactive controlling terminal reachable by a human), not
slow.

**Practical implication — treat this as a genuine blocker, not a retry-until-it-works
problem.** Don't keep re-issuing `colab drivemount` hoping timing lines up; it hasn't
across two independent attempts with real user confirmation in between. Open question
for a human/coordinator to resolve: whether channel 2 (`colab-mcp`, a live notebook tab
where `drive.mount()` gets a real interactive popup already carrying the browser
session) is a viable substitute for this specific step, or whether the human needs to
run `colab drivemount` themselves from a terminal with a genuine TTY outside this
agent's sandbox. Do not guess at a workaround here — surface this precise diagnosis and
stop, per the standing rule about not scripting past the Drive-mount human step.
