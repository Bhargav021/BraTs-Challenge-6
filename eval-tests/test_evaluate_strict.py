"""Strict rules = BraTS 2026 PED evaluator (Panoptica config_ped.yaml): plain 26-connected components of GT and
prediction, no grouping, no size cutoffs, one-to-one maximum-Dice matching of overlapping pairs; headline F1 and
global Dice/NSD/HD95; both-empty cases not scored. Verbose output: every FP and missed instance with its size, the
label under it and whether it sits in the tumour."""
import json

import numpy as np
import pytest

from src.metrics.evaluate import checkpoint_score, instance_scores, lesion_scores, main, render_md, score_case, score_run

SHAPE = (40, 40, 40)
SP = (1., 1., 1.)


def cube(origin, size, shape=SHAPE):
    m = np.zeros(shape, bool)
    z, y, x = origin
    dz, dy, dx = (size, size, size) if np.isscalar(size) else size
    m[z:z + dz, y:y + dy, x:x + dx] = True
    return m


def test_speck_next_to_lesion_is_fp_under_strict_but_not_2025():
    g = cube((10, 10, 10), 5)
    p = g | cube((10, 10, 17), 1)  # 1 voxel, 2-voxel gap: 2025 grouping folds it into the TP
    s = instance_scores(g, p, SP)
    assert (s["n_tp"], s["n_fp"], s["n_fn"]) == (1, 1, 0)
    assert s["n_fp_speck"] == 1
    assert s["f1"] == pytest.approx(1 / 1.5)
    assert lesion_scores(g, p, SP)["n_fp"] == 0


def test_one_pred_spanning_two_gt_matches_only_one():
    g = cube((5, 5, 5), 5) | cube((5, 5, 15), 5)  # two 125-voxel lesions
    p = cube((5, 5, 5), (5, 5, 15))  # one 375-voxel slab over both: Dice 0.5 with each
    s = instance_scores(g, p, SP)
    assert (s["n_gt"], s["n_tp"], s["n_fn"], s["n_fp"]) == (2, 1, 1, 0)
    assert s["f1"] == pytest.approx(1 / 1.5)
    assert s["inst_dice"] == pytest.approx(0.5)


def test_two_preds_on_one_gt_one_is_fp_and_counts_as_fragment():
    g = cube((5, 5, 5), (5, 5, 10))  # 250 voxels
    p = cube((5, 5, 5), 5) | cube((5, 5, 11), (5, 5, 4))  # 125 (Dice 2/3) and 100 (Dice 4/7), split at x = 10
    s = instance_scores(g, p, SP)
    assert (s["n_tp"], s["n_fp"]) == (1, 1)
    assert s["inst_dice"] == pytest.approx(250 / 375)
    assert s["global_dice"] == pytest.approx(2 * 225 / 475)
    assert s["lesions"][0]["n_overlap"] == 2  # fragmentation: two predicted pieces on one GT lesion
    assert s["fp"][0]["vox"] == 100 and s["fp"][0]["overlaps_gt"] is True


def test_one_voxel_gt_counts_and_its_miss_is_a_speck_fn():
    s = instance_scores(cube((10, 10, 10), 1), np.zeros(SHAPE, bool), SP)
    assert (s["n_gt"], s["n_fn"], s["n_fn_speck"], s["f1"], s["inst_dice"]) == (1, 1, 1, 0.0, None)
    assert s["fn"][0]["vox"] == 1


def test_both_empty_and_absent_class_fp():
    z = np.zeros(SHAPE, bool)
    both = instance_scores(z, z, SP)  # Panoptica NaN: not scored
    assert (both["f1"], both["global_dice"], both["global_nsd"], both["inst_dice"]) == (None, None, None, None)
    fp = instance_scores(z, cube((10, 10, 10), 1), SP)
    assert (fp["f1"], fp["global_dice"], fp["n_fp"], fp["n_fp_speck"]) == (0.0, 0.0, 1, 1)


def test_matched_pair_surface_metrics_use_spacing():
    g = cube((10, 10, 10), 10)
    s = instance_scores(g, cube((11, 10, 10), 10), (2., 1., 1.))  # 1-voxel shift on axis 0 = 2 mm
    assert s["n_tp"] == 1 and s["inst_hd95"] == pytest.approx(2.0) and s["inst_nsd"] < 1.0


def test_score_case_records_where_each_fp_sits():
    gt = np.zeros(SHAPE, np.uint8)
    gt[cube((5, 5, 5), 10)] = 4          # edema block
    gt[cube((7, 7, 7), 4)] = 2           # NET core inside it
    pred = gt.copy()
    pred[cube((5, 5, 13), 1)] = 2        # NET speck on GT edema, away from the NET core
    pred[cube((30, 30, 30), 3)] = 3      # CC island in background
    s = score_case(gt, pred, SP)
    net_fp, = s["NET"]["fp"]
    assert (net_fp["vox"], net_fp["under"], net_fp["in_tumour"]) == (1, "ED", True)
    cc_fp, = s["CC"]["fp"]
    assert (cc_fp["vox"], cc_fp["under"], cc_fp["in_tumour"]) == (27, "BG", False)


def test_score_run_aggregates_failure_counts_and_md_shows_them(tmp_path):
    gt = np.zeros(SHAPE, np.uint8)
    gt[cube((5, 5, 5), 10)] = 4
    gt[cube((7, 7, 7), 4)] = 2
    pred = gt.copy()
    pred[cube((5, 5, 13), 1)] = 2
    np.savez_compressed(tmp_path / "A.npz", gt=gt, pred_post=pred, pred_raw=pred, spacing=np.ones(3, np.float32),
                        spacing_default=True, soft_mean_in_gt=np.full(4, .5, np.float32), soft_max=np.ones(4, np.float32))
    sc = score_run(tmp_path)
    assert sc["meta"]["rules"] == "strict"
    net = sc["regions"]["NET"]
    assert (net["n_fp"], net["n_fp_speck"], net["fp_under"]["ED"], net["fp_in_tumour"]) == (1, 1, 1, 1)
    assert "## Where it fails" in render_md(sc)
    assert score_run(tmp_path, rules="brats2025")["regions"]["NET"]["n_fp"] == 0  # 2025 grouping hides it


def test_cli_writes_strict_and_2025_scorecards(tmp_path):
    a = np.zeros(SHAPE, np.uint8)
    a[cube((5, 5, 5), 5)] = 2
    np.savez_compressed(tmp_path / "A.npz", gt=a, pred_post=a, pred_raw=a, spacing=np.ones(3, np.float32),
                        spacing_default=True, soft_mean_in_gt=np.full(4, .5, np.float32), soft_max=np.ones(4, np.float32))
    out = tmp_path / "out"
    assert main(["--pred-dir", str(tmp_path), "--out-dir", str(out)]) == 0
    assert json.loads((out / "scorecard.json").read_text())["meta"]["rules"] == "strict"
    assert json.loads((out / "scorecard_brats2025.json").read_text())["meta"]["rules"] == "brats2025"
    assert (out / "scorecard_brats2025.md").exists()


def test_global_metrics_follow_2026_edge_cases():
    # 2026 ranks global (whole-region) Dice/NSD/HD95; both-empty is NaN there and skipped by the mean -> None here
    g, p = cube((5, 5, 5), 5), cube((5, 5, 5), 5) | cube((12, 12, 12), 1)
    s = instance_scores(g, p, SP)
    assert s["global_dice"] == pytest.approx(250 / 251)
    z = np.zeros(SHAPE, bool)
    assert (instance_scores(z, z, SP)["global_dice"], instance_scores(z, z, SP)["global_hd95"]) == (None, None)
    assert (instance_scores(z, p, SP)["global_dice"], instance_scores(z, p, SP)["global_hd95"]) == (0.0, 373.0)
    apart = instance_scores(g, cube((20, 20, 20), 3), SP)  # both present, no overlap: Panoptica gives HD95 inf
    assert (apart["global_dice"], apart["global_nsd"], apart["global_hd95"]) == (0.0, 0.0, 373.0)


def test_score_run_reports_case_presence_confusion(tmp_path):
    def write(cid, gt, pred):
        np.savez_compressed(tmp_path / f"{cid}.npz", gt=gt, pred_post=pred, pred_raw=pred, spacing=np.ones(3, np.float32),
                            spacing_default=False, soft_mean_in_gt=np.full(4, .5, np.float32), soft_max=np.ones(4, np.float32))
    z = np.zeros(SHAPE, np.uint8)
    cc = z.copy(); cc[cube((5, 5, 5), 4)] = 3
    write("TP", cc, cc); write("FP", z, cc); write("FN", cc, z); write("TN", z, z)
    r = score_run(tmp_path)["regions"]["CC"]
    assert r["presence"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert r["n_scored"] == 3  # TN not scored; FP on an absent class and the miss score 0
    assert r["f1_mean"] == pytest.approx(1 / 3) and r["global_dice_mean"] == pytest.approx(1 / 3)


def test_f1_ckpt_ignores_gt_specks_but_never_fp():
    """D-018 (option b): a GT speck (<= 10 voxels) is an ignore region for the checkpoint F1. Missing it costs
    nothing, finding it earns nothing, every unmatched prediction is still an FP. Exact 2026 F1 is unchanged."""
    gt = cube((5, 5, 5), 8) | cube((30, 30, 30), 1)          # one lesion + a 1-voxel GT speck
    miss = instance_scores(gt, cube((5, 5, 5), 8), SP)
    assert miss["f1"] == pytest.approx(2 / 3) and miss["f1_ckpt"] == 1.0
    found = instance_scores(gt, gt.copy(), SP)
    assert found["f1"] == 1.0 and found["f1_ckpt"] == 1.0
    found_fp = instance_scores(gt, gt | cube((20, 20, 20), 1), SP)   # found speck excused, FP speck counted
    assert found_fp["f1_ckpt"] == pytest.approx(1 / 1.5)          # speck-as-TP would give 0.8, dropping the FP 1.0
    fp = instance_scores(gt, cube((5, 5, 5), 8) | cube((20, 20, 20), 1), SP)   # FP speck away from GT
    assert fp["f1_ckpt"] == pytest.approx(1 / 1.5) and fp["f1"] == pytest.approx(1 / 2)
    only_speck = instance_scores(cube((30, 30, 30), 1), np.zeros(SHAPE, bool), SP)
    assert only_speck["f1"] == 0.0 and only_speck["f1_ckpt"] is None   # nothing left to score
    absent_fp = instance_scores(np.zeros(SHAPE, bool), cube((20, 20, 20), 2), SP)
    assert absent_fp["f1_ckpt"] == 0.0                        # a class predicted where none exists still scores 0


def test_checkpoint_score_hand_computed():
    means = {"ET": {"f1_ckpt": 0.6, "global_dice": 0.3, "global_nsd": 0.0},   # region mean 0.3
             "CC": {"f1_ckpt": 1.0, "global_dice": 0.8, "global_nsd": 0.6},   # region mean 0.8
             "ED": {"f1_ckpt": None, "global_dice": None, "global_nsd": None}}  # every case both-empty: left out
    assert checkpoint_score(means) == pytest.approx(0.55)
    assert checkpoint_score({"ED": {"f1_ckpt": None, "global_dice": None, "global_nsd": None}}) is None


def test_score_run_summary_uses_checkpoint_score(tmp_path):
    gt = np.zeros(SHAPE, np.uint8)
    gt[cube((5, 5, 5), 6)] = 2
    pred = gt.copy()
    pred[cube((20, 20, 20), 2)] = 2  # NET FP speck: F1 2/3
    np.savez_compressed(tmp_path / "A.npz", gt=gt, pred_post=pred, pred_raw=pred, spacing=np.ones(3, np.float32),
                        spacing_default=False, soft_mean_in_gt=np.full(4, .5, np.float32), soft_max=np.ones(4, np.float32))
    sc = score_run(tmp_path)
    reg = sc["regions"]
    expect = checkpoint_score({r: {k: reg[r][f"{k}_mean"] for k in ("f1_ckpt", "global_dice", "global_nsd")} for r in reg})
    assert sc["summary"]["checkpoint_score"] == pytest.approx(expect)
    assert reg["ET"]["n_scored"] == 0 and reg["NET"]["f1_mean"] == pytest.approx(2 / 3)
    assert reg["NET"]["f1_ckpt_mean"] == pytest.approx(2 / 3)   # the FP speck counts in both
    assert "Checkpoint score" in render_md(sc)
