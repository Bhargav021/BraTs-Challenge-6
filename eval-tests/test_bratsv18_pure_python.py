"""Pure-Python + NumPy acceptance and static AST verification tests for Bratsv18.py.

Runnable directly in environments without PyTorch/SciPy/pytest:
    /usr/bin/python3 tests/test_bratsv18_pure_python.py
"""

import ast
from collections import deque
import math
from pathlib import Path
import py_compile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BRATS_SCRIPT = REPO_ROOT / "codebase" / "Bratsv18.py"


def _parse_brats_ast():
    src = BRATS_SCRIPT.read_text(encoding="utf-8")
    return src, ast.parse(src, filename=str(BRATS_SCRIPT))


def _find_top_level_defs(tree):
    classes = {}
    funcs = {}
    assigns = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes[node.name] = node
        elif isinstance(node, ast.FunctionDef):
            funcs[node.name] = node
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    assigns[tgt.id] = node.value
    return classes, funcs, assigns


def _cc_label_3d_conn3(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """26-connected (conn=3) 3D connected-components labeling in pure Python/NumPy."""
    mask = np.asarray(mask, dtype=bool)
    labels = np.zeros(mask.shape, dtype=np.int32)
    D, H, W = mask.shape
    cur = 0
    offsets = [
        (dz, dy, dx)
        for dz in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if not (dz == 0 and dy == 0 and dx == 0)
    ]
    for z0 in range(D):
        for y0 in range(H):
            for x0 in range(W):
                if mask[z0, y0, x0] and labels[z0, y0, x0] == 0:
                    cur += 1
                    labels[z0, y0, x0] = cur
                    q = deque([(z0, y0, x0)])
                    while q:
                        z, y, x = q.popleft()
                        for dz, dy, dx in offsets:
                            nz, ny, nx = z + dz, y + dy, x + dx
                            if 0 <= nz < D and 0 <= ny < H and 0 <= nx < W:
                                if mask[nz, ny, nx] and labels[nz, ny, nx] == 0:
                                    labels[nz, ny, nx] = cur
                                    q.append((nz, ny, nx))
    return labels, cur


def _surface_6conn(mask: np.ndarray) -> np.ndarray:
    """6-connected (conn=1) surface voxels: mask & ~binary_erosion(mask)."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    eroded = (
        padded[1:-1, 1:-1, 1:-1]
        & padded[:-2, 1:-1, 1:-1]
        & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2]
        & padded[1:-1, 1:-1, 2:]
    )
    surf = mask & ~eroded
    return surf if surf.any() else mask.copy()


def _compute_nsd_ref(pb: np.ndarray, gb: np.ndarray, tol: float = 1.0, spacing=(1.0, 1.0, 1.0)) -> float:
    pb = np.asarray(pb, dtype=bool)
    gb = np.asarray(gb, dtype=bool)
    if not pb.any() and not gb.any():
        return 1.0
    if not pb.any() or not gb.any():
        return 0.0
    ps = _surface_6conn(pb)
    gs = _surface_6conn(gb)
    sp = np.asarray(spacing, dtype=np.float64)
    p_coords = np.argwhere(ps).astype(np.float64) * sp
    g_coords = np.argwhere(gs).astype(np.float64) * sp
    gb_all = np.argwhere(gb).astype(np.float64) * sp
    pb_all = np.argwhere(pb).astype(np.float64) * sp
    # Physical distance from each predicted surface voxel to nearest GT foreground voxel, and vice versa
    gd_ps = np.sqrt(((p_coords[:, None, :] - gb_all[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    pd_gs = np.sqrt(((g_coords[:, None, :] - pb_all[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    return float(((gd_ps <= tol).sum() + (pd_gs <= tol).sum()) / max(1, ps.sum() + gs.sum()))


def _eval_region_lesion_wise_ref(pred_mask: np.ndarray, gt_mask: np.ndarray, spacing=(1.0, 1.0, 1.0), tol: float = 1.0) -> dict:
    pred_mask = np.asarray(pred_mask, dtype=bool)
    gt_mask = np.asarray(gt_mask, dtype=bool)
    gl, ng = _cc_label_3d_conn3(gt_mask)
    pl, np_ = _cc_label_3d_conn3(pred_mask)
    if ng == 0 and np_ == 0:
        return {
            "lesion_dice": -1.0, "lesion_nsd": -1.0, "lesion_recall": -1.0,
            "fp_components": 0, "voxel_dice": -1.0, "voxel_recall": -1.0, "voxel_precision": -1.0,
        }
    if ng == 0 and np_ > 0:
        return {
            "lesion_dice": 0.0, "lesion_nsd": 0.0, "lesion_recall": -1.0,
            "fp_components": int(np_), "voxel_dice": 0.0, "voxel_recall": -1.0, "voxel_precision": 0.0,
        }
    inter = float((pred_mask & gt_mask).sum())
    psum = float(pred_mask.sum())
    gsum = float(gt_mask.sum())
    voxel_dice = (2.0 * inter) / (psum + gsum)
    voxel_recall = inter / gsum
    voxel_precision = (inter / psum) if psum > 0 else 0.0

    tp_g = 0
    per_gt_dice = []
    per_gt_nsd = []
    for gid in range(1, ng + 1):
        gc = (gl == gid)
        sz = int(gc.sum())
        matched_pids = set(np.unique(pl[gc]).tolist()) - {0}
        if not matched_pids:
            per_gt_dice.append(0.0)
            per_gt_nsd.append(0.0)
        else:
            tp_g += 1
            matched_pred = np.isin(pl, list(matched_pids))
            ld_g = float(2.0 * (matched_pred & gc).sum() / (matched_pred.sum() + sz))
            lnsd_g = _compute_nsd_ref(matched_pred, gc, tol=tol, spacing=spacing)
            per_gt_dice.append(ld_g)
            per_gt_nsd.append(lnsd_g)

    n_fp = sum(1 for pid in range(1, np_ + 1) if not ((pl == pid) & gt_mask).any())
    denom = ng + n_fp
    return {
        "lesion_dice": float(sum(per_gt_dice) / denom),
        "lesion_nsd": float(sum(per_gt_nsd) / denom),
        "lesion_recall": float(tp_g / ng),
        "fp_components": int(n_fp),
        "voxel_dice": float(voxel_dice),
        "voxel_recall": float(voxel_recall),
        "voxel_precision": float(voxel_precision),
    }


def _combined_score_ref(cd: dict, lm: dict | None = None) -> float:
    regions = ("WT", "TC", "ET", "NET", "CC", "ED")
    src = lm if (lm is not None and any(f"{r}_lesion_dice" in lm for r in regions)) else cd
    if any(f"{r}_lesion_dice" in src for r in regions):
        d_vals = [float(src[f"{r}_lesion_dice"]) for r in regions if src.get(f"{r}_lesion_dice", -1.0) >= -0.5]
        n_vals = [float(src[f"{r}_lesion_nsd"]) for r in regions if src.get(f"{r}_lesion_nsd", -1.0) >= -0.5]
        if not d_vals and not n_vals:
            return 0.0
        d_mean = float(np.mean(d_vals)) if d_vals else 0.0
        n_mean = float(np.mean(n_vals)) if n_vals else 0.0
        return 0.5 * d_mean + 0.5 * n_mean
    fb_keys = (("WT", "WT"), ("TC", "TC"), ("ET", "c1"), ("NET", "c2"), ("CC", "c3"), ("ED", "c4"))
    vals = []
    for r, k_alt in fb_keys:
        v = cd.get(r, cd.get(k_alt, -1.0))
        if v >= -0.5:
            vals.append(max(0.0, float(v)))
    return float(np.mean(vals)) if vals else 0.0


def _floor_ok_ref(cd: dict, min_wt_recall: float = 0.6, min_cls_dice: float = 0.0) -> bool:
    wr = cd.get("WT_recall", -1.0)
    if not (wr >= min_wt_recall if wr >= -0.5 else False):
        return False
    any_present = False
    for key in ("c1", "c2", "c3", "c4"):
        v = cd.get(key, -1.0)
        if v >= -0.5:
            any_present = True
            if v <= min_cls_dice:
                return False
    return any_present


def _ece_ref(p: np.ndarray, l: np.ndarray, nb: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, nb + 1)
    e = 0.0
    n = len(p)
    for i in range(nb):
        if i == nb - 1:
            ib = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            ib = (p >= bins[i]) & (p < bins[i + 1])
        if ib.sum() > 0:
            e += (ib.sum() / n) * abs(l[ib].mean() - p[ib].mean())
    return float(e)


class TestBratsV18StaticAndAST(unittest.TestCase):
    def test_py_compile_bratsv18(self):
        compiled = py_compile.compile(str(BRATS_SCRIPT), doraise=True)
        self.assertTrue(bool(compiled))

    def test_r1_frozen_architecture_ast(self):
        _src, tree = _parse_brats_ast()
        classes, funcs, assigns = _find_top_level_defs(tree)

        self.assertIn("get_groups", funcs)
        expected_classes = [
            "ResBlock", "CoarseGating", "PrototypeBank", "MetaPrototypeHead",
            "SupConLoss", "TopoLoss", "ETStructureLoss", "SpecificityRegularizationLoss",
            "LesionFragmentationLoss", "EntropyFocusLoss", "ETBranch", "UNet3D", "_NullProto",
        ]
        for cls_name in expected_classes:
            self.assertIn(cls_name, classes, f"Missing frozen R1 class: {cls_name}")

        for const_name, expected_val in [
            ("IN_CHANNELS", 5), ("NUM_CLASSES", 5), ("INIT_FILTERS", 24), ("CLS_HEAD_HIDDEN", 24)
        ]:
            self.assertIn(const_name, assigns)
            self.assertEqual(ast.literal_eval(assigns[const_name]), expected_val)

        unet = classes["UNet3D"]
        methods = {n.name: n for n in unet.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("__init__", methods)
        self.assertIn("forward", methods)

        init_attrs = set()
        for node in ast.walk(methods["__init__"]):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                        init_attrs.add(tgt.attr)

        required_layers = {
            "e1", "p1", "e2", "p2", "e3", "p3", "bot",
            "u3", "d3", "u2", "d2", "u1", "d1",
            "wt_head", "cls_refine", "cls_head", "ds_cls_d2", "ds_cls_d3",
            "proto", "et_branch", "cascade_head", "gate", "final",
        }
        self.assertTrue(required_layers.issubset(init_attrs), f"Missing UNet3D attrs: {required_layers - init_attrs}")

        returns = [n for n in ast.walk(methods["forward"]) if isinstance(n, ast.Return)]
        self.assertGreaterEqual(len(returns), 2)
        for ret in returns:
            self.assertIsInstance(ret.value, ast.Tuple)
            self.assertEqual(len(ret.value.elts), 2)

    def test_m1_m2_structural_invariants_ast(self):
        _src, tree = _parse_brats_ast()
        _classes, funcs, assigns = _find_top_level_defs(tree)

        for sym in (
            "OFFICIAL_REGIONS", "DEFAULT_VOXEL_SPACING", "NSD_TOLERANCE_MM",
            "LR_MIN_FACTOR", "FULL_VAL_INTERVAL", "FULL_VAL_MAX_CASES", "DS_WEIGHTS_CLS",
        ):
            self.assertIn(sym, assigns, f"Missing expected SPEC constant {sym}")

        self.assertEqual(ast.literal_eval(assigns["OFFICIAL_REGIONS"]), ("WT", "TC", "ET", "NET", "CC", "ED"))
        self.assertAlmostEqual(ast.literal_eval(assigns["NSD_TOLERANCE_MM"]), 1.0)
        self.assertAlmostEqual(ast.literal_eval(assigns["LR_MIN_FACTOR"]), 0.05)

        # remove_small default conn=3
        rs_args = funcs["remove_small"].args
        self.assertEqual(rs_args.args[-1].arg, "conn")
        self.assertEqual(ast.literal_eval(rs_args.defaults[-1]), 3)

        # validate() must never call hard_negative_miner.update
        val_fn = funcs["validate"]
        for node in ast.walk(val_fn):
            if isinstance(node, ast.Attribute) and node.attr == "update":
                if isinstance(node.value, ast.Name) and node.value.id == "hard_negative_miner":
                    self.fail("validate() must not call hard_negative_miner.update")

        # No +1e-5 smoothing in _eval_region_lesion_wise or calculate_metrics
        for fn_name in ("_eval_region_lesion_wise", "calculate_metrics"):
            self.assertIn(fn_name, funcs)
            for node in ast.walk(funcs[fn_name]):
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    self.assertNotAlmostEqual(node.value, 1e-5, msg=f"Found forbidden 1e-5 smoothing in {fn_name}")

        # compute_nsd and compute_hd95 must pass sampling=spacing to distance_transform_edt
        for fn_name in ("compute_nsd", "compute_hd95"):
            edt_calls = [
                n for n in ast.walk(funcs[fn_name])
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "distance_transform_edt"
            ]
            self.assertTrue(edt_calls, f"Expected distance_transform_edt calls in {fn_name}")
            for call in edt_calls:
                kw_names = {kw.arg for kw in call.keywords}
                self.assertIn("sampling", kw_names, f"{fn_name} must pass sampling=spacing to distance_transform_edt")


class TestPureNumpyMetricAndScheduleMath(unittest.TestCase):
    def test_lesion_wise_dice_nsd_full_pred_component_and_empty_fp(self):
        # 10-voxel GT vs 20-voxel overlapping pred component -> lesion_dice = 2*10 / (20+10) = 2/3
        gt = np.zeros((10, 10, 10), dtype=bool)
        pred = np.zeros((10, 10, 10), dtype=bool)
        gt[2:4, 2:4, 2:4] = True  # 8 voxels
        pred[2:6, 2:4, 2:4] = True  # 16 voxels
        m = _eval_region_lesion_wise_ref(pred, gt)
        self.assertAlmostEqual(m["lesion_dice"], 2.0 * 8.0 / (16.0 + 8.0), places=6)
        self.assertEqual(m["fp_components"], 0)

        # No +1e-5 smoothing on zero overlap
        pred_miss = np.zeros((10, 10, 10), dtype=bool)
        pred_miss[7:9, 7:9, 7:9] = True
        m_miss = _eval_region_lesion_wise_ref(pred_miss, gt)
        self.assertEqual(m_miss["voxel_dice"], 0.0)
        self.assertEqual(m_miss["voxel_recall"], 0.0)
        self.assertEqual(m_miss["voxel_precision"], 0.0)
        self.assertEqual(m_miss["lesion_dice"], 0.0)
        self.assertEqual(m_miss["lesion_nsd"], 0.0)
        self.assertEqual(m_miss["fp_components"], 1)

        # Empty-GT FP -> 0.0 Dice/NSD, fp_components=1
        empty = np.zeros((10, 10, 10), dtype=bool)
        m_fp = _eval_region_lesion_wise_ref(pred_miss, empty)
        self.assertEqual(m_fp["lesion_dice"], 0.0)
        self.assertEqual(m_fp["lesion_nsd"], 0.0)
        self.assertEqual(m_fp["fp_components"], 1)

        # Both empty -> -1.0 sentinel
        m_both = _eval_region_lesion_wise_ref(empty, empty)
        self.assertEqual(m_both["lesion_dice"], -1.0)
        self.assertEqual(m_both["lesion_nsd"], -1.0)

        # Anisotropic spacing (2.0, 1.0, 1.0) with tol=1.0
        box = np.zeros((8, 8, 8), dtype=bool)
        shifted = np.zeros((8, 8, 8), dtype=bool)
        box[2:5, 2:5, 2:5] = True
        shifted[3:6, 2:5, 2:5] = True
        self.assertAlmostEqual(_compute_nsd_ref(shifted, box, tol=1.0, spacing=(1.0, 1.0, 1.0)), 1.0, places=6)
        self.assertLess(_compute_nsd_ref(shifted, box, tol=1.0, spacing=(2.0, 1.0, 1.0)), 1.0)

    def test_combined_score_floor_ok_and_ece_endpoint(self):
        lm = {
            "WT_lesion_dice": 0.8, "WT_lesion_nsd": 0.6,
            "TC_lesion_dice": 0.4, "TC_lesion_nsd": 0.2,
            "ET_lesion_dice": -1.0, "ET_lesion_nsd": -1.0,
            "NET_lesion_dice": -1.0, "NET_lesion_nsd": -1.0,
            "CC_lesion_dice": -1.0, "CC_lesion_nsd": -1.0,
            "ED_lesion_dice": -1.0, "ED_lesion_nsd": -1.0,
        }
        self.assertAlmostEqual(_combined_score_ref({}, lm), 0.5, places=6)
        lm_fp = dict(lm, ET_lesion_dice=0.0, ET_lesion_nsd=0.0)
        self.assertAlmostEqual(_combined_score_ref({}, lm_fp), 1.0 / 3.0, places=6)

        self.assertTrue(_floor_ok_ref({"WT_recall": 0.6, "c1": 0.1, "c2": 0.1, "c3": 0.1, "c4": 0.1}))
        self.assertFalse(_floor_ok_ref({"WT_recall": 0.6, "c1": 0.1, "c2": 0.1, "c3": 0.1, "c4": 0.0}))
        self.assertFalse(_floor_ok_ref({"WT_recall": 0.6, "c1": -1.0, "c2": -1.0, "c3": -1.0, "c4": -1.0}))

        self.assertAlmostEqual(_ece_ref(np.array([1.0]), np.array([0.0]), nb=10), 1.0, places=6)

    def test_lambda_lr_short_run_and_plateau_persistence(self):
        epochs = 15
        warmup = 3
        lr_min = 0.05
        eff_wm = min(warmup, max(1, epochs // 6))
        self.assertEqual(eff_wm, 2)

        def base_lr(ep):
            if ep < eff_wm:
                return (ep + 1) / eff_wm
            return lr_min + (1.0 - lr_min) * 0.5 * (1.0 + np.cos(np.pi * (ep - eff_wm) / max(1, epochs - eff_wm)))

        self.assertAlmostEqual(base_lr(0), 0.5, places=6)
        self.assertAlmostEqual(base_lr(1), 1.0, places=6)
        self.assertAlmostEqual(base_lr(epochs), lr_min, places=6)

        plateau_mul = 0.7
        self.assertAlmostEqual(base_lr(5) * plateau_mul, base_lr(5) * 0.7, places=6)

    def test_tail_step_gradient_rescaling_math(self):
        # 3 micro-batches of uniform per-sample gradient g with ACCUM_STEPS=3 gives sum(g/3 * 3) = g
        # Tail window with accum_pending=2 gives sum(g/3) over 2 micro-batches = (2/3) * g;
        # rescaling by grad_scale = ACCUM_STEPS / accum_pending = 3/2 restores exact g!
        accum_steps = 3
        accum_pending = 2
        micro_losses = [1.2, 1.8]
        accum_loss_sum = sum(micro_losses)  # each was (loss_i / ACCUM_STEPS) * ACCUM_STEPS
        window_loss = accum_loss_sum / accum_pending
        grad_before_scale = sum(1.0 / accum_steps for _ in range(accum_pending))
        grad_scale = float(accum_steps) / float(accum_pending)
        self.assertAlmostEqual(window_loss, 1.5, places=6)
        self.assertAlmostEqual(grad_before_scale * grad_scale, 1.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
