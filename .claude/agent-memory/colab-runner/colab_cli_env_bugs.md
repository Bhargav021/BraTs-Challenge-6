---
name: colab-cli-env-bugs
description: Known environment-level bugs in the local `colab` CLI install that break automation commands (drivemount, exec) and their fixes/workarounds
metadata:
  type: project
---

## jupyter-kernel-client version breaks all `colab` automation commands

Symptom: `colab drivemount -s <run>` (and likely any automation op that goes through
`runtime.execute_code`, e.g. `colab exec`) fails immediately with:

```
AttributeError: module 'jupyter_kernel_client' has no attribute 'KernelClient'
```

Cause: `google-colab-cli` (installed via `uv tool install google-colab-cli`, lives at
`~/.local/share/uv/tools/google-colab-cli/`) declares an unpinned dependency on
`jupyter-kernel-client`. Versions `>=1.0.0` (confirmed on 1.0.1) renamed the class from
`KernelClient` to `JupyterKernelClient`, but the installed colab-cli (v0.6.0, confirmed
2026-08-31) still calls `jupyter_kernel_client.KernelClient(...)`. `uv tool list` reports
`google-colab-cli v0.6.0` and `colab update` reports "up to date" — this is not fixed by
updating colab-cli itself.

**Fix**: downgrade `jupyter-kernel-client` inside the tool's own venv (confirmed `0.15.0`
still has the `KernelClient` class):

```
uv pip install --python ~/.local/share/uv/tools/google-colab-cli/bin/python3.14 "jupyter-kernel-client==0.15.0"
```

This is a venv-local pip install, not a project change — nothing to commit. It will
likely be silently reverted by any future `uv tool install --reinstall` or similar for
`google-colab-cli`, so if drivemount/exec suddenly throws the AttributeError again,
re-apply this downgrade first before assuming the session or task is broken.

**How to apply**: run this proactively at the start of a colab-runner session (or the
first time any automation command throws this specific AttributeError) before assuming
the Colab VM/session itself is unhealthy — the bug is 100% local-machine-side, not a
Colab VM/session problem. See also [[colab-drivemount-oauth-flow]].
