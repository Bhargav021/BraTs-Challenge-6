"""src/infer.py on tiny fake scans with a random-init UNet3D (CPU)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src import infer  # noqa: E402
from src.data import preprocess as pp  # noqa: E402

B = infer.B
SHAPE = (48, 48, 40)


@pytest.fixture(autouse=True)
def _synthetic_layout(monkeypatch):
    monkeypatch.setattr(infer, "TRAIN_HW", SHAPE[1:])  # let the tiny fake scans pass the layout guard
    for n in ("CACHE_VERSION", "CLAHE_DIR", "CLAHE_MODS", "GRAD_IDX", "IN_CHANNELS"):
        monkeypatch.setattr(B, n, getattr(B, n))


@pytest.fixture
def small_model(monkeypatch):
    monkeypatch.setattr(B, "INIT_FILTERS", 8)
    monkeypatch.setattr(B, "PATCH_SIZE", SHAPE)


def _label():
    lab = torch.zeros(SHAPE, dtype=torch.int64)
    lab[5:15, 5:15, 5:15] = 2   # 1000 voxels NET
    lab[30:34, 30:34, 25:29] = 1  # 64 voxels ET
    return lab


def _make(tmp_path, val_ids=("A.pt", "B.pt"), corrupt=()):
    data = tmp_path / "data"
    data.mkdir()
    torch.manual_seed(0)
    for i, cid in enumerate(("T.pt",) + tuple(val_ids)):
        if cid in corrupt:
            (data / cid).write_bytes(b"garbage")
            continue
        d = {"image": torch.randn(5, *SHAPE).half(), "label": _label()}
        if i == 2:
            d["spacing"] = torch.tensor([1.0, 1.0, 2.0])
        torch.save(d, data / cid)
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train_ids": ["T.pt"], "val_ids": list(val_ids)}))
    m = B.UNet3D(f=8, use_sigmoid=B.USE_SIGMOID_HEADS, use_et_branch=B.USE_ET_BRANCH)
    ckpt = tmp_path / "best.pt"
    torch.save({"model": m.state_dict(), "epoch": 3, "combined_score": 0.1}, ckpt)
    return ["--ckpt", str(ckpt), "--splits", str(splits), "--data-dir", str(data),
            "--out-dir", str(tmp_path / "out"), "--device", "cpu"]


def test_writes_npz_and_meta(tmp_path, small_model):
    assert infer.main(_make(tmp_path)) == 0
    out = tmp_path / "out"
    a = np.load(out / "A.npz")
    for k in ("pred_raw", "pred_post", "gt"):
        assert a[k].dtype == np.uint8 and a[k].shape == SHAPE
    assert np.array_equal(a["gt"], _label().numpy())
    assert a["spacing"].dtype == np.float32 and bool(a["spacing_default"]) is True
    assert a["soft_mean_in_gt"].dtype == np.float32 and a["soft_mean_in_gt"].shape == (4,)
    assert np.isfinite(a["soft_mean_in_gt"][:2]).all() and np.isnan(a["soft_mean_in_gt"][2:]).all()
    assert a["soft_max"].shape == (4,)
    b = np.load(out / "B.npz")
    assert bool(b["spacing_default"]) is False and b["spacing"].tolist() == [1.0, 1.0, 2.0]
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["ckpt_epoch"], meta["ckpt_combined_score"], meta["n_ok"]) == (3, 0.1, 2)
    assert (meta["gate"], meta["tta"], meta["failed"]) == ("wt", False, [])
    assert meta["n_total"] == 2


def test_failed_case_recorded(tmp_path, small_model):
    assert infer.main(_make(tmp_path, val_ids=("A.pt", "C.pt"), corrupt=("C.pt",))) == 0
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert [f["id"] for f in meta["failed"]] == ["C"] and meta["n_ok"] == 1
    assert (tmp_path / "out" / "A.npz").exists()


def test_wrong_layout_case_recorded_as_failed(tmp_path, small_model):
    args = _make(tmp_path, val_ids=("A.pt", "C.pt"))
    bad = tmp_path / "data" / "C.pt"
    torch.save({"image": torch.randn(5, 48, 48, 48).half(), "label": torch.zeros(48, 48, 48, dtype=torch.int64)}, bad)
    assert infer.main(args) == 0
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert [f["id"] for f in meta["failed"]] == ["C"] and "training layout" in meta["failed"][0]["error"]
    assert meta["n_ok"] == 1 and not (tmp_path / "out" / "C.npz").exists()


def test_no_gate_flag_sets_global(tmp_path, small_model, monkeypatch):
    seen, orig = [], B.sliding_window_inference

    def spy(*a, **k):
        seen.append(B.WT_CONDITIONAL_GATING)
        return orig(*a, **k)

    monkeypatch.setattr(B, "sliding_window_inference", spy)
    args = _make(tmp_path)
    assert infer.main(args) == 0
    assert infer.main(args + ["--no-gate"]) == 0
    assert seen == [True, True, False, False]
    assert B.WT_CONDITIONAL_GATING is True  # restored for in-process callers
    assert json.loads((tmp_path / "out" / "meta.json").read_text())["gate"] == "none"


def test_labels_only_skips_model(tmp_path):
    args = _make(tmp_path)
    i = args.index("--ckpt")
    del args[i:i + 2]
    assert infer.main(args + ["--labels-only", "--split", "all"]) == 0
    audit = json.loads((tmp_path / "out" / "label_audit.json").read_text())
    assert sorted(audit) == ["A", "B", "T"]
    assert audit["A"]["voxels"] == [64, 1000, 0, 0]
    assert audit["A"]["comp_sizes"] == {"1": [64], "2": [1000], "3": [], "4": []}


def test_missing_ckpt_without_labels_only_errors(tmp_path):
    args = _make(tmp_path)
    i = args.index("--ckpt")
    del args[i:i + 2]
    with pytest.raises(SystemExit):
        infer.main(args)


def test_predictions_follow_prob_map(tmp_path, small_model, monkeypatch):
    lab = _label()
    pm = torch.zeros(5, *SHAPE)
    pm[0] = 1.0
    pm[0][lab == 2], pm[2][lab == 2] = 0.1, 0.9    # NET cube predicted NET at 0.9
    pm[0][lab == 1], pm[3][lab == 1] = 0.6, 0.4    # ET cube: CC at 0.4 loses to bg
    monkeypatch.setattr(B, "sliding_window_inference", lambda *a, **k: pm.clone())
    assert infer.main(_make(tmp_path)) == 0
    a = np.load(tmp_path / "out" / "A.npz")
    want = np.where(lab.numpy() == 2, 2, 0)
    assert np.array_equal(a["pred_raw"], want) and np.array_equal(a["pred_post"], want)
    assert a["soft_mean_in_gt"][:2] == pytest.approx([0.0, 0.9])
    assert a["soft_max"] == pytest.approx([0.0, 0.9, 0.4, 0.0])


def test_invalid_spacing_flagged_default(tmp_path, small_model):
    args = _make(tmp_path)
    data = tmp_path / "data"
    d = torch.load(data / "A.pt", weights_only=False)
    d["spacing"] = torch.tensor([0.0, 1.0, 1.0])  # invalid -> falls back to (1,1,1)
    torch.save(d, data / "A.pt")
    assert infer.main(args) == 0
    a = np.load(tmp_path / "out" / "A.npz")
    assert bool(a["spacing_default"]) is True and a["spacing"].tolist() == [1.0, 1.0, 1.0]


def test_all_cases_failing_returns_nonzero(tmp_path, small_model):
    args = _make(tmp_path, val_ids=("C.pt",), corrupt=("C.pt",))
    assert infer.main(args) == 1
    assert json.loads((tmp_path / "out" / "meta.json").read_text())["n_ok"] == 0


def test_failed_case_removes_stale_npz(tmp_path, small_model):
    args = _make(tmp_path, val_ids=("A.pt", "C.pt"), corrupt=("C.pt",))
    out = tmp_path / "out"
    out.mkdir()
    (out / "C.npz").write_bytes(b"stale from an earlier run")
    infer.main(args)
    assert not (out / "C.npz").exists()


def test_labels_only_records_corrupt_file(tmp_path):
    args = _make(tmp_path, val_ids=("A.pt", "C.pt"), corrupt=("C.pt",))
    i = args.index("--ckpt")
    del args[i:i + 2]
    assert infer.main(args + ["--labels-only", "--split", "val"]) == 0
    audit = json.loads((tmp_path / "out" / "label_audit.json").read_text())
    assert "error" in audit["C"] and audit["A"]["voxels"] == [64, 1000, 0, 0]


def test_resume_checkpoint_layout_loads(tmp_path, small_model):
    # Bratsv18 resume checkpoints keep weights under model_state_dict (no best ckpt if floor never passed)
    args = _make(tmp_path)
    ckpt = Path(args[args.index("--ckpt") + 1])
    ck = torch.load(ckpt, weights_only=False)
    torch.save({"model_state_dict": ck["model"], "epoch": 11, "optimizer_state_dict": {}}, ckpt)
    assert infer.main(args) == 0
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert (meta["ckpt_epoch"], meta["n_ok"]) == (11, 2)


def _v2_ckpt(tmp_path, grad=(2, 0)):  # random-init f=8 model, flags.input = v2 spec with in_ch 4
    m = B.UNet3D(in_ch=4, f=8, grad_idx=grad)
    p = tmp_path / "v2best.pt"
    torch.save({
        "model": m.state_dict(), "epoch": 1, "combined_score": 0.0,
        "flags": {"input": {"cache": "v2", "in_ch": 4, "grad_idx": list(grad), "clahe_mods": []}},
    }, p)
    return p


def test_v2_npz_cache_space_and_native_nifti(tmp_path, v2_cache, small_model, monkeypatch):
    monkeypatch.setattr(B, "PATCH_SIZE", (32, 32, 32))
    argv = [
        "--ckpt", str(_v2_ckpt(tmp_path)), "--splits", str(v2_cache["splits"]),
        "--data-dir", str(v2_cache["base"]), "--out-dir", str(tmp_path / "o"),
        "--nifti-dir", str(tmp_path / "n"), "--device", "cpu",
    ]
    assert infer.main(argv) == 0
    i = v2_cache["val_ids"][0]
    c = pp.load_case(v2_cache["base"] / f"{i}.pt")
    a = np.load(tmp_path / "o" / f"{i}.npz")
    assert np.array_equal(a["gt"], c["label"].numpy()) and a["pred_post"].shape == tuple(c["label"].shape)
    nii = nib.load(tmp_path / "n" / f"{i}.nii.gz")
    assert nii.shape == tuple(c["meta"]["orig_shape"]) and np.allclose(nii.affine, c["meta"]["affine_native"])
    assert np.array_equal(np.asarray(nii.dataobj), pp.to_native(a["pred_post"], c["meta"]))
    assert json.loads((tmp_path / "o" / "meta.json").read_text())["input_spec"]["grad_idx"] == [2, 0]


def test_v2_unlabeled_case_nifti_only(tmp_path, v2_cache, small_model, monkeypatch):  # Review Focus 1
    monkeypatch.setattr(B, "PATCH_SIZE", (32, 32, 32))
    uid = v2_cache["unlabeled_id"]
    splits = tmp_path / "unlab_splits.json"
    splits.write_text(json.dumps({"train_ids": v2_cache["train_ids"], "val_ids": [uid]}))
    ckpt = _v2_ckpt(tmp_path)

    out1, nii_dir = tmp_path / "o1", tmp_path / "n1"
    argv1 = [
        "--ckpt", str(ckpt), "--splits", str(splits), "--data-dir", str(v2_cache["base"]),
        "--out-dir", str(out1), "--nifti-dir", str(nii_dir), "--device", "cpu",
    ]
    assert infer.main(argv1) == 0
    assert (nii_dir / f"{uid}.nii.gz").exists()
    assert not (out1 / f"{uid}.npz").exists()
    meta1 = json.loads((out1 / "meta.json").read_text())
    assert meta1["unlabeled"] == [uid]

    out2 = tmp_path / "o2"
    argv2 = [
        "--ckpt", str(ckpt), "--splits", str(splits), "--data-dir", str(v2_cache["base"]),
        "--out-dir", str(out2), "--device", "cpu",
    ]
    infer.main(argv2)
    meta2 = json.loads((out2 / "meta.json").read_text())
    assert "no label" in meta2["failed"][0]["error"]


def test_infer_module_imports_from_evals_dir(tmp_path):  # Review Focus 3
    r = subprocess.run(
        [sys.executable, "-m", "src.infer", "--help"],
        cwd=infer.REPO / "Evals",
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    assert r.returncode == 0, r.stderr


def test_b0_checkpoint_builds_plain_unet_and_never_gates(tmp_path, small_model, monkeypatch):
    from src.models.plain_unet import PlainUNet
    for k in ("RECIPE", *B.B0_RECIPE):
        monkeypatch.setattr(B, k, getattr(B, k))
    monkeypatch.setattr(B, "B0_INIT_FILTERS", 8)
    args = _make(tmp_path)
    m = PlainUNet(in_ch=5, f=8, patch=SHAPE)
    torch.save({"model": m.state_dict(), "epoch": 3, "combined_score": 0.1, "flags": {"recipe": "b0"}}, tmp_path / "best.pt")
    assert infer.main(args) == 0                              # strict load: the b0 recipe built a PlainUNet
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert (meta["recipe"], meta["gate"]) == ("b0", "none")  # untrained WT head never gates a b0 model


def test_save_probs_stores_float16_softmax(tmp_path, small_model):
    assert infer.main(_make(tmp_path) + ["--save-probs"]) == 0
    a = np.load(tmp_path / "out" / "A.npz")
    assert a["probs"].dtype == np.float16 and a["probs"].shape == (5, *SHAPE)
    assert np.array_equal(a["probs"].astype(np.float32).argmax(0), a["pred_raw"])
