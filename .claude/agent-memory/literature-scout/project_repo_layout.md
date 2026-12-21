---
name: project-repo-layout
description: Where literature notes live and where the v18 code and eval scripts actually are (they differ from CLAUDE.md)
metadata:
  type: project
---

- Literature notes are written to /home/bhargav/BraTS2025/BraTS/docs/literature/ (a sibling dir named BraTS, not BraTs-Challenge-6). Only README.md existed there on 2026-12-17.
- In BraTs-Challenge-6 the git status showed docs/ and src/ (diagnose.py, infer.py, metrics/evaluate.py) as deleted in the working tree but present at HEAD; restore from git before editing.
- v18 training code is a monolith at /home/bhargav/BraTS2025/BraTs-Challenge-6/codebase/Bratsv18.py (DualHeadSegLoss around line 1399, WT-gated fusion around line 1225, config constants around lines 427-525). Label mapping fixed to official 1=ET, 2=NET, 3=CC, 4=ED in v17.

**Why:** CLAUDE.md describes a target src/ layout that does not match the working tree.
**How to apply:** verify paths with Glob before writing port plans.
