# Fixed before the run: coarse ED-only network (net.py)
Arms: ctx (3-level U-Net on a 128 mm cube at 4 mm) and point (same inputs, 1x1x1 layers, no context). Both add a smooth correction to P0's full-resolution ED margin; the correction starts at 0. 300 steps, last step, no choice on scores.
PASS: ctx ED Dice at least +0.015 over P0 with lower bound above 0, false-alarm cases at most 31, and ctx above point.
STOP: ctx below +0.005, or held-out loss of ctx not below the held-out loss of point.
Anything between: unresolved, a GPU version is only justified as a gamble.

Amendment 03:22, before any held-out loss or score was read (only training losses of point folds 0-4 and ctx fold 0 seen): ctx widths 16/32/48 to 8/16/32 and random 96 mm training cubes, because 11 min per fold broke the laptop limit. Pass and stop rules unchanged.
