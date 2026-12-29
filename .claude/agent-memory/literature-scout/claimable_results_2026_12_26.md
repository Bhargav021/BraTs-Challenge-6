---
name: claimable-results-2026-12-26
description: Published targets (OOF, 2025/2026 PED val/test), prior-art status of our findings, venue dates, leaderboard status; note at BraTS/docs/literature/2026-12-26-claimable-results.md
metadata:
  type: project
---

Full note: /home/bhargav/BraTS2025/BraTS/docs/literature/2026-12-26-claimable-results.md (read it before re-researching).

Key facts (dated 2026-12-26):
- Closest published OOF comparators: Rai et al. 2026 (5-fold ResEnc-L, 236 cases, global DSC CC 0.223, ED 0.177, WT 0.864, TC 0.846; official 2026 val CC 0.144, ED 0.000) and DKFZ nnUNet_brats2024-ped model card (per-label CV Dice plain: ET .544 NET .796 CC .211 ED .168). Our P0 fold 0 (CC .207, ED .098) is at par except ED.
- Official 2026 PED overview is MICCAI 2026 satellite paper BraTS_PEDs_000 (17 teams, 109 test, PermRanker). papers.miccai.org is behind a bot wall; WebFetch cannot open it. Per-region test numbers NOT found. Official 2025 PED overview NOT found.
- 2026 official validation: ED ~0.000 for all teams and TC==WT, so ED probably barely present in the val reference (my inference). 2025 tables: ED Dice == ED NSD, so ED score is mostly binary presence.
- Prior-art status: 3a presence/FP partly published (Rai presence head, 2511.00449 FP term, Vaidya 2023 PMC10084501); 3b ED vs NET partly (Vaidya 2023 says overlap; DMG edema in 25% PLOS ONE); 3c oracle ladder not found on PEDs (adult post-treatment glioma Talpur 2026 has an oracle ceiling); 3d volume aux not found on PEDs (VP-Net 2509.04273, MS-RSuper 2602.20994); 3e pre-registration not found, paired CIs rare.
- Venues: ISBI 4-page and MIDL full-paper deadlines passed; MIDL short paper TBD; SPIE closed; ISBI 1-page abstract 1 Feb 2027 (non-archival); MICCAI 2027 Auckland main deadline 25 Feb 2027 (unverified); BrainLes 2027 call not out (estimate June-July 2027); MELBA rolling.
- Leaderboard: Synapse pages are JS-only, cannot be rendered; 2025 Lighthouse listed "Closed" (unverified); ask on the forum.

**Why:** the user wants a no-SOTA, error-budget plus negative-results contribution and needs targets in matching metrics.
**How to apply:** do not re-search these; extend. If asked for 2026 per-region test numbers, the only route is the user opening the MICCAI PDF in a browser.
