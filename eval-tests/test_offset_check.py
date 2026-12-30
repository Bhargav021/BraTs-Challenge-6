"""ED and ET offsets (experiments/offset_check/CARD.md)."""
import importlib.util
from pathlib import Path

import numpy as np

p = Path(__file__).resolve().parents[1] / "experiments/offset_check/offset_check.py"
spec = importlib.util.spec_from_file_location("offset_check", p)
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)


def voxels(*rows):
    """Each row: probabilities of (BG, ET, NET, CC, ED). raw = argmax, as the network does."""
    p = np.array(rows, np.float32).T
    return np.log(p), p.argmax(0).astype(np.uint8)


def test_shift_zero_equals_raw():
    lp, raw = voxels([.6, .1, .1, .1, .1], [.1, .6, .1, .1, .1], [.1, .1, .4, .3, .1], [.1, .1, .3, .4, .1], [.1, .1, .1, .1, .6])
    assert raw.tolist() == [0, 1, 2, 3, 4]
    for tissue in (1, 4):
        assert O.offset(lp, raw, tissue, 0).tolist() == raw.tolist()


def test_ed_shift_hand_computed():
    # +1.5 is a factor of 4.48 on ED. v0: ED .20 vs NET .60, .90 > .60 -> ED. v1: ED .10 vs NET .70, .45 < .70 -> stays NET
    # v2: ED .15 vs CC .50, .67 > .50 -> ED. v3: already ED. v4: ED .05 vs ET .80 -> stays ET
    lp, raw = voxels([.05, .05, .60, .10, .20], [.05, .05, .70, .10, .10], [.05, .10, .20, .50, .15], [.05, .05, .10, .10, .70], [.05, .80, .05, .05, .05])
    assert raw.tolist() == [2, 2, 3, 4, 1]
    assert O.offset(lp, raw, 4, 1.5).tolist() == [4, 2, 4, 4, 1]


def test_background_never_changes():
    # v0 is background although ED .30 beats every other tumour class
    lp, raw = voxels([.55, .05, .05, .05, .30], [.05, .05, .60, .10, .20])
    assert O.offset(lp, raw, 4, 1.5).tolist() == [0, 4]


def test_et_shift_never_gives_ed_and_touches_only_et():
    # -1.5 is a factor of 0.22 on ET. v0: ET .50 -> .11, ED .30 is next but not allowed: NET .12. v1: same with CC .12
    # v2: ET .80 vs NET .10, .18 > .10 -> stays ET. v3: not ET, raw NET although p says CC (rounding): kept
    lp, raw = voxels([.03, .50, .12, .05, .30], [.03, .50, .05, .12, .30], [.02, .80, .10, .04, .04], [.05, .05, .40, .45, .05])
    raw[3] = 2
    assert O.offset(lp, raw, 1, -1.5).tolist() == [2, 3, 1, 2]


def test_pass_rule_edges():
    assert O.verdict(1e-9, 22, 20) == "PASS"  # two extra false-alarm cases are allowed
    assert O.verdict(1e-9, 23, 20) == "FAIL"  # three are not
    assert O.verdict(0.0, 20, 20) == "FAIL"   # lower bound must be above 0


def refused(runs):
    try:
        O.half_maps(runs)
    except SystemExit as e:
        return str(e)


def test_half_refuses_an_empty_folder(tmp_path):
    assert "HF0" in refused(tmp_path)


def fake_runs(root, n, scored):
    """Five completed runs holding n empty map files between them."""
    for k in range(5):
        d = root / f"HF{k}"
        (d / "maps").mkdir(parents=True)
        (d / "run.json").write_text('{"status": "completed"}')
        if k in scored:
            (d / "scored.sha256").write_text("x")
    for i in range(n):
        (root / f"HF{i % 5}/maps/c{i:03}.npz").write_bytes(b"")
    return root


def test_half_refuses_an_unscored_run(tmp_path):
    msg = refused(fake_runs(tmp_path, 259, {0, 1, 2, 4}))
    assert msg and "HF3" in msg and "scored" in msg


def test_half_needs_259_distinct_patients(tmp_path):
    msg = refused(fake_runs(tmp_path / "a", 258, range(5)))
    assert msg and "259" in msg
    b = fake_runs(tmp_path / "b", 258, range(5))
    (b / "HF1/maps/c000.npz").write_bytes(b"")  # 259 files, 258 patients
    msg = refused(b)
    assert msg and "259" in msg
    assert len(O.half_maps(fake_runs(tmp_path / "c", 259, range(5)))) == 259


def test_scoring_path_on_a_tiny_patient(tmp_path):
    # a 12^3 cube of tumour, truth ED everywhere, the network says NET with ED close behind: only ED +1.5 recovers it
    T = np.zeros((16, 16, 16), bool)
    T[2:14, 2:14, 2:14] = True
    n = int(T.sum())
    f = tmp_path / "c.npz"
    np.savez(f, ix=np.flatnonzero(T), shape=T.shape, p=np.tile(np.array([[.05], [.05], [.55], [.05], [.30]], np.float16), n),
             gt=np.full(n, 4, np.uint8), raw=np.full(n, 2, np.uint8), spacing=np.ones(3, np.float32))
    V, F = O.score_all([f])
    ed = list(O.C.REGIONS).index("ED")
    assert V.shape[:2] == (1, 3)  # baseline, ED candidate, ET candidate
    assert V[0, :, ed, 1].tolist() == [0.0, 1.0, 0.0]  # ED global Dice


def test_half_report_reads_the_veto_and_judges_only_kept(tmp_path, monkeypatch, capsys):
    # synthetic scores: ED candidate better in every patient (lower end above 0), 2 more false alarms; ET vetoed
    (tmp_path / "veto.log").write_text("VETO ED KEEP\nVETO ET DROP\n")
    V = np.random.default_rng(1).uniform(.2, .6, (259, 1, 6, 3)).repeat(3, 1)
    V[:, 1] += .01
    F = np.zeros((259, 3, 3), int)
    F[:2, 1, 2] = 1
    monkeypatch.setattr(O, "HERE", tmp_path)
    monkeypatch.setattr(O, "half_maps", lambda runs: [])
    monkeypatch.setattr(O, "score_all", lambda files: (V, F))
    O.half()
    out = capsys.readouterr().out
    assert "ED rare change +0.0100" in out and "false-alarm cases 0 -> 2  PASS" in out
    assert "ET: dropped by the veto, not judged" in out and "not new patients" in out
