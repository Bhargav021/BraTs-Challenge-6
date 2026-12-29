"""Hand-built volumes pinning the BraTS lesion-wise conventions in src/metrics/evaluate.py."""
import json

import numpy as np
import pytest

from src.metrics.evaluate import lesion_scores, main, render_md, score_case, score_run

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
    r = lesion_scores(cube((10, 10, 10), 2), np.zeros(SHAPE, bool), (1., 1., 1.))  # 8 mm3 <= 10
    assert (r["dice"], r["nsd"], r["hd95"], r["n_gt"], r["n_gt_tiny"]) == (1.0, 1.0, 0.0, 0, 1)


def test_pred_on_tiny_gt_is_not_fp():
    # reference: pred components overlapping any GT lesion (even a dropped tiny one) are not FP
    g = cube((10, 10, 10), 2)
    r = lesion_scores(g, g | cube((10, 10, 12), (2, 2, 4)), (1., 1., 1.))  # 24-voxel pred kept, overlaps tiny GT
    assert (r["dice"], r["n_fp"], r["n_gt"]) == (1.0, 0, 0)


def test_spacing_applies_to_array_axes():
    g = cube((10, 10, 10), 10)
    along0 = lesion_scores(g, cube((11, 10, 10), 10), (2., 1., 1.))  # 1-voxel shift on axis 0 = 2 mm
    along2 = lesion_scores(g, cube((10, 10, 11), 10), (2., 1., 1.))  # 1-voxel shift on axis 2 = 1 mm
    assert along0["nsd"] < 1.0 and along0["hd95"] == pytest.approx(2.0)
    assert along2["nsd"] == pytest.approx(1.0) and along2["hd95"] == pytest.approx(1.0)


def test_lesion_touching_volume_edge():
    g = cube((0, 0, 0), 5)
    p = cube((0, 0, 0), (5, 5, 12))  # one pred slab running along the edge
    r = lesion_scores(g, p, (1., 1., 1.))
    assert (r["n_tp"], r["n_fp"]) == (1, 0)
    assert r["dice"] == pytest.approx(2 * 125 / (125 + 300))


def test_threshold_uses_mm3():
    g = cube((10, 10, 10), (1, 2, 3))  # 6 voxels
    assert lesion_scores(g, g.copy(), (2., 1., 1.))["n_gt"] == 1  # 12 mm3 > 10
    assert lesion_scores(g, g.copy(), (1., 1., 1.))["n_gt"] == 0  # 6 mm3 <= 10


def test_dilation_merges_close_gt():
    near = cube((5, 5, 5), 5) | cube((20, 5, 5), 5)  # 10-voxel gap: 5 dilations each side touch
    far = cube((5, 5, 5), 5) | cube((21, 5, 5), 5)  # 11-voxel gap
    assert lesion_scores(near, near.copy(), (1., 1., 1.))["n_gt"] == 1
    assert lesion_scores(far, far.copy(), (1., 1., 1.))["n_gt"] == 2


def test_one_pred_spans_two_gt():
    g = cube((5, 5, 5), 5) | cube((22, 5, 5), 5)  # 12-voxel gap: stays two lesions
    p = cube((5, 5, 5), (22, 5, 5))
    r = lesion_scores(g, p, (1., 1., 1.))
    assert (r["n_gt"], r["n_tp"], r["n_fp"]) == (2, 2, 0)
    assert r["dice"] == pytest.approx(2 * 125 / (125 + 550))


def test_pred_specks_dropped_after_grouping():
    # 2025 PED: predicted lesions are grouped by the same dilation, then groups <= 10 voxels are deleted
    z = np.zeros(SHAPE, bool)
    speck = lesion_scores(z, cube((10, 10, 10), 2), (1., 1., 1.))  # 8 voxels: deleted, both empty
    assert (speck["dice"], speck["n_fp"]) == (1.0, 0)
    pair = lesion_scores(z, cube((10, 10, 10), 2) | cube((10, 10, 16), 2), (1., 1., 1.))  # 16 voxels, one group
    assert pair["n_fp"] == 1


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
    s = score_case(gt, pred, (1., 1., 1.), "brats2025")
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
    sc = score_run(tmp_path, rules="brats2025")
    assert sc["meta"]["n_failed"] == 1
    ed = sc["regions"]["ED"]
    assert (ed["n_cases"], ed["n_gt_present"], ed["n_both_empty"]) == (2, 1, 1)
    assert ed["dice_mean"] == pytest.approx(1.0) and ed["dice_mean_present"] == pytest.approx(1.0)
    net = sc["regions"]["NET"]  # A: both empty (1.0), B: present and missed (0.0)
    assert net["dice_mean"] == pytest.approx(0.5) and net["dice_mean_present"] == pytest.approx(0.0)
    assert sc["regions"]["CC"]["dice_mean_present"] is None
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
    assert json.loads((out / "scorecard_brats2025.json").read_text())["regions"]["NET"]["dice_mean"] == 1.0
    assert json.loads((out / "scorecard.json").read_text())["regions"]["NET"]["global_dice_mean"] == 1.0
    assert "| NET |" in (out / "scorecard.md").read_text() and "| NET |" in (out / "scorecard_brats2025.md").read_text()


def test_meta_nan_sanitized(tmp_path):
    a = np.zeros(SHAPE, np.uint8)
    _write_case(tmp_path, "A", a, a)
    (tmp_path / "meta.json").write_text('{"ckpt_combined_score": NaN, "failed": []}')
    sc = score_run(tmp_path)
    assert sc["meta"]["ckpt_combined_score"] is None
    json.dumps(sc, allow_nan=False)


def test_empty_pred_dir_fails_loudly(tmp_path):
    with pytest.raises(SystemExit):
        score_run(tmp_path)


def test_scorecard_md_table_is_well_formed(tmp_path):
    a = np.zeros(SHAPE, np.uint8)
    _write_case(tmp_path, "A", a, a)
    for rules in ("strict", "brats2025"):
        md = render_md(score_run(tmp_path, rules=rules))
        rows = [l for l in md.splitlines() if l.startswith("|")]
        assert len({l.count("|") for l in rows}) == 1  # header, separator and rows share a column count
        assert set(rows[1].replace("|", "")) == {"-"}


def test_interrupted_tmp_npz_is_ignored(tmp_path):
    a = np.zeros(SHAPE, np.uint8)
    a[cube((5, 5, 5), 5)] = 2
    _write_case(tmp_path, "A", a, a)
    (tmp_path / ".B.tmp.npz").write_bytes(b"half-written")
    assert list(score_run(tmp_path)["cases"]) == ["A"]


def test_spacing_default_and_incomplete_run_are_surfaced(tmp_path):
    a = np.zeros(SHAPE, np.uint8)
    a[cube((5, 5, 5), 5)] = 2
    _write_case(tmp_path, "A", a, a)
    (tmp_path / "meta.json").write_text(json.dumps({"n_total": 3, "n_ok": 1, "failed": []}))
    sc = score_run(tmp_path)
    assert sc["meta"]["n_spacing_default"] == 1 and sc["meta"]["incomplete"] is True
    md = render_md(sc)
    assert "spacing" in md and "INCOMPLETE" in md


def test_nsd_averages_the_two_directed_fractions():
    # 2025 reference (nnU-Net normalized_surface_dice): (frac pred-surface within tol + frac GT-surface within tol) / 2.
    # A small pred in the corner of a large GT has ~96% of its surface within 1 mm but covers few GT surface points:
    # the mean of fractions stays >= 0.48; pooling the points (the old formula) would give < 0.2.
    g, p = cube((10, 10, 10), 10), cube((10, 10, 10), 3)
    r = lesion_scores(g, p, (1., 1., 1.))
    assert r["n_tp"] == 1 and r["nsd"] > 0.45
