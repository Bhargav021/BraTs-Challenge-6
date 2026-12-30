"""Small cut fix (experiments/cut_fix/CARD.md): rename() only changes names inside P0's tumour."""
import importlib.util
from pathlib import Path

import numpy as np

p = Path(__file__).resolve().parents[1] / "experiments/cut_fix/cut_fix.py"
spec = importlib.util.spec_from_file_location("cut_fix", p)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

RULE = ([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])


def voxels(*rows):
    """Each row: probabilities of (BG, ET, NET, CC, ED). raw = argmax, as P0 does."""
    p = np.array(rows, np.float32).T
    return np.log(p), p.argmax(0).astype(np.uint8)


def test_zero_settings_equal_p0():
    lp, raw = voxels([.6, .1, .1, .1, .1], [.1, .6, .1, .1, .1], [.1, .1, .4, .3, .1], [.1, .1, .3, .4, .1], [.1, .1, .1, .1, .6])
    assert C.rename(lp, raw, np.ones((5, 4)), 0, 0, RULE).tolist() == raw.tolist() == [0, 1, 2, 3, 4]


def test_background_never_changes():
    lp, raw = voxels([.9, .02, .02, .03, .03], [.1, .45, .4, .03, .02])
    out = C.rename(lp, raw, np.zeros((2, 4)), -1.5, 4, RULE)  # neutral brightness
    assert out[0] == 0 and out[1] == 2  # the tumour voxel does change, so the shift was applied


def test_et_shift_and_brightness_rule_change_the_right_voxels():
    # v0: ET .45 vs NET .40, log ratio .118 < 1.5, so the shift makes it NET; its x = -1 keeps it NET
    # v1: ET .80 vs NET .10, log ratio 2.08 > 1.5, stays ET
    # v2: NET .45 / CC .40, margin -.118, x = +1: -.118 + 4*1 > 0 -> CC
    # v3: CC .45 / NET .40, margin +.118, x = -1: .118 - 4 < 0 -> NET
    # v4: NET .70 / CC .10, margin -1.9, |margin| < 5 but x = 0 -> stays NET
    # v5: CC .998 / NET .001, margin 6.9 >= 5: brightness is not asked
    lp, raw = voxels([.05, .45, .40, .05, .05], [.02, .80, .10, .04, .04], [.05, .05, .45, .40, .05],
                     [.05, .05, .40, .45, .05], [.05, .05, .70, .10, .10], [.0005, .0002, .001, .998, .0003])
    x = np.zeros((6, 4))
    x[:, 0] = [-1, 0, 1, -1, 0, -10]
    assert raw.tolist() == [1, 1, 2, 3, 2, 3]
    assert C.rename(lp, raw, x, -1.5, 0, RULE).tolist() == [2, 1, 2, 3, 2, 3]
    assert C.rename(lp, raw, x, -1.5, 4, RULE).tolist() == [2, 1, 3, 2, 2, 3]


def test_no_cc_seed_patient_unchanged():
    lp, raw = voxels([.05, .45, .40, .05, .05], [.05, .05, .45, .40, .05], [.05, .05, .40, .45, .05])
    x = np.ones((3, 4))
    assert C.rename(lp, raw, x, 0, 4, None).tolist() == raw.tolist() == [1, 2, 3]
    assert C.rename(lp, raw, x, -1.5, 4, None).tolist() == [2, 2, 3]  # ET shift only


def test_has_seed_needs_20_confident_voxels_on_each_side():
    cc, net = [.001, .001, .01, .987, .001], [.001, .001, .987, .01, .001]
    assert C.has_seed(*voxels(*[cc] * 20, *[net] * 20))
    assert not C.has_seed(*voxels(*[cc] * 19, *[net] * 20))
    assert not C.has_seed(*voxels(*[cc] * 20, *[net] * 19))


def test_verdict_needs_both_parts():
    assert C.verdict(.001, [20, 43, 29], 0.0) == "PASS"
    assert C.verdict(0.0, [20, 43, 29], 0.0) == "FAIL"      # lower bound must be above 0
    assert C.verdict(.001, [21, 43, 29], 0.0) == "FAIL"     # one false-alarm case too many
    assert C.verdict(.001, [20, 43, 29], -1e-6) == "FAIL"   # second network got worse
