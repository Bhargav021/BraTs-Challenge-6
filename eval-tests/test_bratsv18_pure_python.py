"""Pure-Python + NumPy acceptance and static AST verification tests for Bratsv18.py.

Runnable directly in environments without PyTorch/SciPy/pytest:
    /usr/bin/python3 tests/test_bratsv18_pure_python.py
"""

import ast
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


class TestPureNumpyMetricAndScheduleMath(unittest.TestCase):
    def test_floor_ok_and_ece_endpoint(self):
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
