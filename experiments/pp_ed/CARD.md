# ED piece rule, re-tuned out of fold (ED-1 + ED-2; written 2026-12-28, before any result)

Question: does a better keep-or-drop rule for predicted ED pieces beat the fixed 400-voxel rule of D-019 on patients the rule never saw?
Data: 259 P0 out-of-fold maps. Everything except the ED rule stays as D-019. A dropped piece takes the label of the tumour it touches.
- ED-1: minimum size in {0, 25, 50, 100, 200, 400, 800}, with or without "must touch ET, NET or CC".
- ED-2: logistic model per piece on log size, core contact, top and mean ED probability, median FLAIR and T1N relative to head tissue outside the
  predicted tumour. Target: the piece overlaps true ED. Keep threshold in {0.1, 0.2 ... 0.9}. Inner cross-fitting for the threshold.
Cross-fitting: choose on 4 folds by strict checkpoint score, apply to the fifth, pool the five.
Prediction: ED-1 null; ED-2 at most +0.005 checkpoint score.
Adopt a rule only if the paired bootstrap 95% CI of the checkpoint score is above 0 AND ED false-alarm cases do not rise above 29. Then the topic is closed either way.
