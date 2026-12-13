"""Hand-built volumes pinning the BraTS lesion-wise conventions in src/metrics/evaluate.py."""
import json

import numpy as np
import pytest

from src.metrics.evaluate import lesion_scores, main, score_case, score_run

SHAPE = (40, 40, 40)


def cube(origin, size, shape=SHAPE):
    m = np.zeros(shape, bool)
    z, y, x = origin
    dz, dy, dx = (size, size, size) if np.isscalar(size) else size
    m[z:z + dz, y:y + dy, x:x + dx] = True
    return m


def test_perfect_match():
    g = cube((10, 10, 10), 5)
    r = lesion_scores(g, g.copy(), (1., 1., 1.))
    assert (r["dice"], r["nsd"], r["hd95"], r["n_tp"]) == (1.0, 1.0, 0.0, 1)


def test_complete_miss():
    r = lesion_scores(cube((10, 10, 10), 5), np.zeros(SHAPE, bool), (1., 1., 1.))
    assert (r["dice"], r["nsd"], r["hd95"], r["n_fn"]) == (0.0, 0.0, 374.0, 1)


def test_one_of_two_found():
    a, b = cube((5, 5, 5), 5), cube((5, 5, 25), 5)
    r = lesion_scores(a | b, a.copy(), (1., 1., 1.))
    assert r["n_gt"] == 2 and r["n_tp"] == 1 and r["n_fn"] == 1
    assert r["dice"] == pytest.approx(0.5)


def test_fp_component_halves_score():
    a = cube((5, 5, 5), 5)
    r = lesion_scores(a, a | cube((30, 30, 30), 5), (1., 1., 1.))
    assert r["n_fp"] == 1 and r["dice"] == pytest.approx(0.5)
    assert r["hd95"] == pytest.approx(187.0)  # (0 + 374) / 2


def test_both_empty_scores_one():
    z = np.zeros(SHAPE, bool)
    r = lesion_scores(z, z.copy(), (1., 1., 1.))
    assert (r["dice"], r["nsd"], r["hd95"], r["n_gt"]) == (1.0, 1.0, 0.0, 0)


def test_gt_empty_pred_present():
    r = lesion_scores(np.zeros(SHAPE, bool), cube((10, 10, 10), 5), (1., 1., 1.))
    assert (r["dice"], r["nsd"], r["hd95"], r["n_fp"]) == (0.0, 0.0, 374.0, 1)


def test_tiny_gt_lesion_ignored():
    r = lesion_scores(cube((10, 10, 10), 3), np.zeros(SHAPE, bool), (1., 1., 1.))
    assert (r["dice"], r["n_gt"], r["n_gt_tiny"]) == (1.0, 0, 1)


def test_threshold_uses_mm3():
    g = cube((10, 10, 10), (3, 3, 4))  # 36 voxels
    assert lesion_scores(g, g.copy(), (2., 1., 1.))["n_gt"] == 1  # 72 mm3 > 50
    assert lesion_scores(g, g.copy(), (1., 1., 1.))["n_gt"] == 0  # 36 mm3 <= 50


def test_dilation_merges_close_gt():
    g = cube((5, 5, 5), 5) | cube((12, 5, 5), 5)  # 2-voxel gap
    assert lesion_scores(g, g.copy(), (1., 1., 1.))["n_gt"] == 1


def test_one_pred_spans_two_gt():
    g = cube((5, 5, 5), 5) | cube((18, 5, 5), 5)  # 8-voxel gap: stays two lesions
    p = cube((5, 5, 5), (18, 5, 5))
    r = lesion_scores(g, p, (1., 1., 1.))
    assert (r["n_gt"], r["n_tp"], r["n_fp"]) == (2, 2, 0)
    assert r["dice"] == pytest.approx(2 * 125 / (125 + 450))


def test_shift_one_voxel():
    r = lesion_scores(cube((10, 10, 10), 10), cube((11, 10, 10), 10), (1., 1., 1.))
    assert 0.85 < r["dice"] < 0.95
    assert r["nsd"] == pytest.approx(1.0)


def test_regions_from_labels():
    gt = np.zeros(SHAPE, np.uint8)
    for lab, org in zip((1, 2, 3, 4), ((2, 2, 2), (2, 30, 2), (30, 2, 2), (30, 30, 30))):
        gt[cube(org, 5)] = lab
    pred = gt.copy()
    pred[pred == 4] = 0  # ED lesion missed
    s = score_case(gt, pred, (1., 1., 1.))
    assert s["TC"]["dice"] == pytest.approx(1.0)  # TC = 1+2+3, unaffected by ED
    assert s["WT"]["dice"] == pytest.approx(0.75)  # 3 of 4 lesions
    assert s["ED"]["dice"] == 0.0 and s["ET"]["dice"] == pytest.approx(1.0)


def _write_case(d, cid, gt, pred, soft_et=np.nan):
    np.savez_compressed(
        d / f"{cid}.npz", gt=gt.astype(np.uint8), pred_post=pred.astype(np.uint8),
        pred_raw=pred.astype(np.uint8), spacing=np.ones(3, np.float32), spacing_default=True,
        soft_mean_in_gt=np.array([soft_et, .5, .5, .5], np.float32), soft_max=np.ones(4, np.float32))


def test_score_run_counts_failed_and_empty(tmp_path):
    a = np.zeros(SHAPE, np.uint8)
    a[cube((5, 5, 5), 5)] = 4  # ED present, predicted perfectly
    b = np.zeros(SHAPE, np.uint8)
    b[cube((5, 5, 5), 5)] = 2  # NET present, missed; ED absent in both
    _write_case(tmp_path, "A", a, a)
    _write_case(tmp_path, "B", b, np.zeros(SHAPE, np.uint8), soft_et=0.07)
    (tmp_path / "meta.json").write_text(json.dumps({"failed": [{"id": "X", "error": "boom"}]}))
    sc = score_run(tmp_path)
    assert sc["meta"]["n_failed"] == 1
    ed = sc["regions"]["ED"]
    assert (ed["n_cases"], ed["n_gt_present"], ed["n_both_empty"]) == (2, 1, 1)
    assert ed["dice_mean"] == pytest.approx(1.0)
    assert sc["regions"]["WT"]["worst5"] == ["B", "A"]
    assert sc["cases"]["B"]["soft"]["mean_in_gt"]["ET"] == pytest.approx(0.07)
    assert sc["cases"]["A"]["soft"]["mean_in_gt"]["ET"] is None
    json.dumps(sc, allow_nan=False)  # NaN-free, valid JSON


def test_cli_writes_scorecard(tmp_path):
    a = np.zeros(SHAPE, np.uint8)
    a[cube((5, 5, 5), 5)] = 2
    _write_case(tmp_path, "A", a, a)
    out = tmp_path / "out"
    assert main(["--pred-dir", str(tmp_path), "--out-dir", str(out)]) == 0
    assert json.loads((out / "scorecard.json").read_text())["regions"]["NET"]["dice_mean"] == 1.0
    assert "| NET |" in (out / "scorecard.md").read_text()
