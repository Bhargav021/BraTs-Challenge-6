# Direction check 1: where is a large, reachable gain? (written 2026-12-28, before any result; exploratory)

Data: the 259 P0 out-of-fold maps. Scorer: `evaluate.instance_scores`, strict. Every map goes through the D-019 rule. No fitting, no tuned value.

Arms
- P0: self-check, must reproduce rare_score 0.2772 and checkpoint score 0.4897.
- budget_name: inside predicted tumour that is true tumour, use the true tissue (ceiling for naming).
- budget_outline: true tumour outline, network's tissue names (new tumour voxels take the best tumour class).
- tags: a reader states which of ET, CC and ED exist (more than 10 true voxels). Absent tissues are removed from the softmax.
- tags_click: tags plus one click per present tissue, at the deepest point of its largest true piece. The tissue's score is raised for that
  patient until the clicked voxel wins by 1 logit; only the piece connected to the click changes.
- tags_rclick: the same with a random voxel of that piece (seed 0), a careless click.
- tags_ball: control. The same click only paints a ball of radius 5 voxels inside the predicted tumour. It uses no network knowledge.

Predictions: budget_name is the largest; tags about +0.08 checkpoint score; tags_click beats tags_ball on CC global Dice.
Reading: the reader-guided direction is worth a design only if tags_rclick beats tags AND tags_ball on rare_score with 95% CIs above 0.
Limits: tags and clicks come from the ground truth, so they are perfect readers. These arms are not automatic and never compare with a leaderboard score.
False alarms: CC and ED false-alarm cases are reported for every arm (zero for the tag arms by construction).
