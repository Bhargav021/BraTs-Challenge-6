---
name: colab-bridge
description: How this project reaches Google Colab from the laptop (colab CLI, colab-mcp live notebook, git + Drive fallback). Use when starting, driving or reading a Colab session.
---

# Colab bridge

- **Primary Colab bridge: the official `colab` CLI** (`google-colab-cli`, installed at
  `~/.local/bin/colab`, authenticated with `--auth oauth2`). `colab new`/`exec`/`run`
  provision and drive GPU sessions headlessly from this machine — no copy-pasting cells
  into a browser tab. `colab log` reads output, `colab download` retrieves checkpoints.
  See `.claude/agents/colab-runner.md` for the full command set.
- **Live-notebook debugging: `colab-mcp`**, a project-scoped MCP server (`.mcp.json`)
  that bridges to a Colab notebook already open in the user's browser — use when the
  human is working in a notebook by hand and wants Claude to see/react to it directly.
- **Legacy fallback: git + Drive mirror.** `scripts/colab_bootstrap.py` prints a cell to
  paste manually; results mirror to `/content/drive/MyDrive/brats_runs/<run_id>/`, read
  via the **MCP Google Drive connector** (`mcp__claude_ai_Google_Drive__*`) since this
  machine has no local Drive mount — not `scripts/tail_run.py`. Only used if the CLI is
  unavailable. See `scripts/colab_ssh_setup.md` for why the cloudflared SSH tunnel this
  originally used was retired (Colab's ToS restricts unmanaged remote shells on free
  tier and kills them without warning; the `colab` CLI's own keep-alive + `colab ssh`
  supersede it).
