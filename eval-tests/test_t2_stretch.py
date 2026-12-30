"""T2W contrast stretch inside P0's tumour (experiments/t2_stretch/CARD.md)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

p = Path(__file__).resolve().parents[1] / "experiments/t2_stretch/stretch.py"
spec = importlib.util.spec_from_file_location("t2_stretch_run", p)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def scan():
    """4 channels, 2 x 2 x 3; T2W (channel 3) is 0..11. Tumour = T2W 2..5, NET = T2W 2, 3, 4 (median 3)."""
    x = torch.zeros(4, 2, 2, 3)
    x[3] = torch.arange(12.0).reshape(2, 2, 3)
    return x, (x[3] >= 2) & (x[3] <= 5), (x[3] >= 2) & (x[3] <= 4)


def test_factor_one_is_identity():
    x, tumour, net = scan()
    assert torch.equal(S.stretch_t2(x, tumour, net, factor=1.0), x)


def test_outside_tumour_unchanged():
    x, tumour, net = scan()
    y = S.stretch_t2(x, tumour, net, factor=1.5)
    assert y[3][tumour].tolist() == [1.5, 3.0, 4.5, 6.0]  # 3 + 1.5 * (2..5 - 3)
    assert torch.equal(y[3][~tumour], x[3][~tumour]) and torch.equal(y[:3], x[:3])


def test_clipped_at_scan_maximum():
    x, tumour, net = scan()
    assert S.stretch_t2(x, tumour, net, factor=10.0)[3].max() == 11  # 3 + 10 * (5 - 3) = 23 without the clip


def test_no_net_voxels_returns_input():
    x, tumour, net = scan()
    assert torch.equal(S.stretch_t2(x, tumour, torch.zeros_like(net)), x)


def test_input_not_changed():
    x, tumour, net = scan()
    before = x.clone()
    S.stretch_t2(x, tumour, net)
    assert torch.equal(x, before)


def voxels(*rows):
    """Each row: probabilities of (BG, ET, NET, CC, ED). raw = argmax, as P0 does."""
    p = np.array(rows, np.float32).T
    return np.log(p), p.argmax(0).astype(np.uint8)


def test_zero_difference_keeps_p0_names():
    lp, raw = voxels([.6, .1, .1, .1, .1], [.1, .6, .1, .1, .1], [.1, .1, .4, .3, .1], [.1, .1, .3, .4, .1], [.1, .1, .1, .1, .6])
    assert S.rename(lp, raw, np.zeros((4, 4))).tolist() == raw.tolist() == [0, 1, 2, 3, 4]


def test_voxels_outside_tumour_never_change():
    lp, raw = voxels([.5, .1, .1, .2, .1], [.1, .1, .4, .3, .1])
    push_cc = np.array([[0], [0], [9], [0]], np.float32).reshape(4, 1)  # only the tumour voxel has a difference
    assert S.rename(lp, raw, push_cc).tolist() == [0, 3]


def test_tumour_at_scan_edge_maps_back():
    tumour = torch.zeros(6, 5, 7, dtype=torch.bool)
    tumour[0, 0, 0] = tumour[0, 1, 0] = tumour[5, 4, 6] = True  # two corners of the scan
    mark = torch.arange(6 * 5 * 7.0).reshape(1, 6, 5, 7)
    sl = S.window(tumour, size=4)
    assert [s.stop - s.start for s in sl] == [4, 4, 4] and all(0 <= s.start and s.stop <= n for s, n in zip(sl, tumour.shape))
    got = S.in_tumour(mark[(..., *sl)].expand(4, -1, -1, -1), tumour, sl)
    inside = torch.zeros_like(tumour)
    inside[sl] = True
    assert got.shape == (4, 3) and torch.equal(got[0], torch.where(inside, mark[0], 0.0)[tumour])  # outside the window: 0


def test_scan_smaller_than_window_fails():
    tumour = torch.zeros(6, 3, 7, dtype=torch.bool)
    tumour[0, 0, 0] = True
    with pytest.raises(AssertionError):
        S.window(tumour, size=4)


q = p.with_name("score.py")
spec = importlib.util.spec_from_file_location("t2_stretch_score", q)


def test_verdict():
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    ok = (0.001, 0.002, [20, 45, 31])  # rare lower bound on 259, rare change on 209, false alarms ET CC ED
    assert C.verdict(*ok) == "PASS"
    assert C.verdict(0.0, ok[1], ok[2]) == C.verdict(ok[0], 0.0, ok[2]) == C.verdict(ok[0], ok[1], [20, 46, 31]) == "FAIL"
