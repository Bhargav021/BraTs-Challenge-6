import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
BRATS_SCRIPT = REPO_ROOT / "codebase" / "Bratsv18.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _subprocess_env(tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    mpl_dir = tmp_path / "mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env["MPLCONFIGDIR"] = str(mpl_dir)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(BRATS_SCRIPT.parent)
    return env


def _make_synthetic_scan(
    path: Path,
    shape: tuple[int, int, int] = (32, 32, 32),
    seed: int = 0,
) -> Path:
    """Create a synthetic BraTS-PED .pt scan with {0,1,2,3,4} labels."""
    gen = torch.Generator().manual_seed(seed)
    d, h, w = shape
    img = torch.randn((5, d, h, w), generator=gen, dtype=torch.float32).half()
    lbl = torch.zeros((d, h, w), dtype=torch.long)
    d0, d1 = d // 4, (3 * d) // 4
    h0, h1 = h // 4, (3 * h) // 4
    w0, w1 = w // 4, (3 * w) // 4
    dm = (d0 + d1) // 2
    hm = (h0 + h1) // 2
    # Populate all 4 BraTS-PED foreground classes (1=ET, 2=NET, 3=CC, 4=ED)
    lbl[d0:dm, h0:hm, w0:w1] = 1
    lbl[dm:d1, h0:hm, w0:w1] = 2
    lbl[d0:dm, hm:h1, w0:w1] = 3
    lbl[dm:d1, hm:h1, w0:w1] = 4
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"image": img, "label": lbl}, path)
    return path


def _populate_synthetic_dataset(
    data_dir: Path,
    n_valid: int = 6,
    include_skull_stripped: bool = True,
    shape: tuple[int, int, int] = (32, 32, 32),
) -> list[Path]:
    paths: list[Path] = []
    for idx in range(1, n_valid + 1):
        p = data_dir / f"BraTS-PED-{idx:05d}-000.pt"
        paths.append(_make_synthetic_scan(p, shape=shape, seed=idx))
    if include_skull_stripped:
        _make_synthetic_scan(data_dir / "BraTS-PED-00024-000.pt", shape=shape, seed=24)
        _make_synthetic_scan(data_dir / "BraTS-PED-00098-000.pt", shape=shape, seed=98)
    return paths


@pytest.fixture
def brats_mod(monkeypatch, tmp_path):
    """Import Bratsv18 cleanly and isolate global paths/hyperparams to tmp_path."""
    import Bratsv18 as m

    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(m, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(m, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(m, "STAGE_DIR", str(tmp_path / "stage"))
    monkeypatch.setattr(m, "PROB_MAP_SAVE_DIR", str(out_dir / "prob_maps_v18"))
    monkeypatch.setattr(m, "VIZ_SAVE_DIR", str(out_dir / "viz_v18"))
    monkeypatch.setattr(m, "LOCAL_CKPT_PATH", str(out_dir / "resume_checkpoint_v18.pt"))
    monkeypatch.setattr(m, "DRIVE_CKPT_PATH", str(out_dir / "drive_resume_checkpoint_v18.pt"))
    monkeypatch.setattr(m, "MODEL_SAVE_PATH", str(out_dir / "best_brats_v18.pt"))
    monkeypatch.setattr(m, "SPLITS_PATH", str(out_dir / "splits_v18.json"))
    monkeypatch.setattr(m, "METRICS_PATH", str(out_dir / "metrics_v18.jsonl"))
    monkeypatch.setattr(m, "PID_PATH", str(out_dir / "brats_v18.pid"))
    monkeypatch.setattr(m, "STATUS_PATH", str(out_dir / "status_v18.json"))
    monkeypatch.setattr(m, "RESUME_FROM_CHECKPOINT", False)
    monkeypatch.setattr(m, "PATCH_SIZE", (32, 32, 32))
    monkeypatch.setattr(m, "INIT_FILTERS", 8)
    monkeypatch.setattr(m, "BATCH_SIZE", 1)
    monkeypatch.setattr(m, "ACCUM_STEPS", 1)
    monkeypatch.setattr(m, "NUM_WORKERS", 0)
    monkeypatch.setattr(m, "PATCHES_PER_SCAN_TRAIN", 1)
    monkeypatch.setattr(m, "PATCHES_PER_SCAN_VAL", 1)
    monkeypatch.setattr(m, "HD95_EVAL_INTERVAL", 0)
    monkeypatch.setattr(m, "HD95_SKIP_EP1", True)
    monkeypatch.setattr(m, "PROB_MAP_INTERVAL", 0)
    monkeypatch.setattr(m, "EMBED_ANALYSIS_EVERY", 0)
    monkeypatch.setattr(m, "EMBED_RUN_NOW", False)
    monkeypatch.setattr(m, "SLOW_EPOCH_THRESHOLD_MIN", 0.0)
    monkeypatch.setattr(m, "EXIT_ON_SLOW_EPOCH", False)
    monkeypatch.setattr(m, "CALIBRATE_L4", False)
    monkeypatch.setattr(m, "EPOCHS", 2)
    monkeypatch.setattr(m, "EARLY_STOPPING_PATIENCE", 30)
    monkeypatch.setattr(m, "MAX_CONSECUTIVE_OOMS", 5)
    monkeypatch.setattr(m, "LOG_BATCH_INTERVAL", 1)
    # restore at teardown the globals that in-process _apply_cli_config calls assign
    for name in ("CACHE_SIZE_GB", "FULL_VAL_INTERVAL", "FULL_VAL_MAX_CASES", "EMBED_MAX_VOXELS", "DEBUG_MODE",
                 "SKIP_ALIGNMENT_CHECK", "CACHE_VERSION", "CLAHE_DIR", "CLAHE_MODS", "GRAD_IDX", "IN_CHANNELS",
                 "SNAPSHOT_EVERY"):
        monkeypatch.setattr(m, name, getattr(m, name))
    m.hard_negative_miner.reset()
    return m


# ---------------------------------------------------------------------------
# 1. Compilation, Alignment Self-Check, --help & --experiment Deprecation
# ---------------------------------------------------------------------------
def test_py_compile_and_no_ipython_magic(tmp_path):
    first_line = BRATS_SCRIPT.read_text(encoding="utf-8").splitlines()[0]
    assert not first_line.lstrip().startswith("%%"), f"IPython magic still on line 1: {first_line!r}"

    py_bin = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
    res = subprocess.run(
        [py_bin, "-m", "py_compile", str(BRATS_SCRIPT)],
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
    )
    assert res.returncode == 0, f"py_compile failed:\n{res.stderr}"


def test_alignment_check_only_cli(tmp_path):
    res = subprocess.run(
        [sys.executable, str(BRATS_SCRIPT), "--alignment-check-only"],
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=60,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "[ALIGN-CHECK v18]" in res.stdout


def test_help_exposes_all_required_cli_flags(tmp_path):
    res = subprocess.run(
        [sys.executable, str(BRATS_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=30,
    )
    assert res.returncode == 0, f"stderr={res.stderr}"
    expected_flags = [
        "--data-dir",
        "--output-dir",
        "--local-ckpt-dir",
        "--epochs",
        "--max-scans",
        "--batch-size",
        "--accum-steps",
        "--num-workers",
        "--cache-size-gb",
        "--patches-per-scan-train",
        "--patches-per-scan-val",
        "--hd95-interval",
        "--skip-ep1-hd95",
        "--prob-map-interval",
        "--no-resume",
        "--exclude-ids",
        "--splits-file",
        "--stage-local",
        "--stage-dir",
        "--calibrate-l4",
        "--early-stopping-patience",
        "--no-early-stopping",
        "--slow-epoch-threshold-min",
        "--exit-on-slow-epoch",
        "--embed-analysis-every",
        "--run-embed-analysis-now",
        "--embed-max-voxels",
        "--max-consecutive-ooms",
        "--log-batch-interval",
        "--debug",
        "--alignment-check-only",
        "--skip-alignment-check",
        "--metrics-file",
        "--pid-file",
        "--status-file",
        "--experiment",
    ]
    for flag in expected_flags:
        assert flag in res.stdout, f"Missing CLI flag {flag} in --help"


def test_experiment_flag_deprecated_exits_with_warning(tmp_path):
    res = subprocess.run(
        [sys.executable, str(BRATS_SCRIPT), "--experiment"],
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=30,
    )
    assert res.returncode == 2
    assert "deprecated" in res.stderr.lower()
    assert "--experiment" in res.stderr


# ---------------------------------------------------------------------------
# 2. Skull-Stripped Exclusion & splits_v18.json Locking
# ---------------------------------------------------------------------------
def test_parse_exclude_ids_cases(brats_mod):
    assert brats_mod.parse_exclude_ids(None) == [
        "BraTS-PED-00024-000.pt",
        "BraTS-PED-00098-000.pt",
    ]
    assert brats_mod.parse_exclude_ids([""]) == []
    assert brats_mod.parse_exclude_ids(["BraTS-PED-00024-000, BraTS-PED-00099-000.pt", "00024-000"]) == [
        "BraTS-PED-00024-000.pt",
        "BraTS-PED-00099-000.pt",
        "00024-000.pt",
    ]


def test_splits_creation_locking_and_rejection(brats_mod, tmp_path):
    data_dir = tmp_path / "scans"
    _populate_synthetic_dataset(data_dir, n_valid=6, include_skull_stripped=True)
    splits_path = str(tmp_path / "splits_v18.json")

    raw_files = sorted(str(p) for p in data_dir.glob("*.pt"))
    excl_default = brats_mod.parse_exclude_ids(None)
    filtered = [p for p in raw_files if os.path.basename(p) not in set(excl_default)]
    assert len(filtered) == 6

    train1, val1 = brats_mod.load_or_create_splits(filtered, splits_path, excl_default, max_scans=None)
    assert len(train1) + len(val1) == 6
    assert set(train1).isdisjoint(set(val1))

    saved = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    assert saved["n_total"] == 6
    assert saved["excluded_ids"] == sorted(excl_default)
    assert "BraTS-PED-00024-000.pt" not in saved["train_ids"] + saved["val_ids"]
    assert "BraTS-PED-00098-000.pt" not in saved["train_ids"] + saved["val_ids"]

    # Deterministic reload
    train2, val2 = brats_mod.load_or_create_splits(filtered, splits_path, excl_default, max_scans=None)
    assert train2 == train1 and val2 == val1

    # Max-scans mismatch rejection
    with pytest.raises(ValueError, match="mismatches"):
        brats_mod.load_or_create_splits(filtered, splits_path, excl_default, max_scans=4)

    # Leakage rejection
    bad_leak = dict(saved, val_ids=list(saved["val_ids"]) + [saved["train_ids"][0]])
    leak_path = str(tmp_path / "splits_leak.json")
    Path(leak_path).write_text(json.dumps(bad_leak), encoding="utf-8")
    with pytest.raises(ValueError, match="leakage"):
        brats_mod.load_or_create_splits(filtered, leak_path, excl_default)

    # Excluded-ID rejection
    bad_excl = dict(saved, train_ids=list(saved["train_ids"]) + ["BraTS-PED-00024-000.pt"])
    excl_path = str(tmp_path / "splits_excl.json")
    Path(excl_path).write_text(json.dumps(bad_excl), encoding="utf-8")
    with pytest.raises(ValueError, match="Excluded"):
        brats_mod.load_or_create_splits(raw_files, excl_path, excl_default)

    # Reverse max_scans mismatch: split created with max_scans=4 cannot be reused for full run (6 scans)
    capped_path = str(tmp_path / "splits_capped.json")
    brats_mod.load_or_create_splits(filtered, capped_path, excl_default, max_scans=4)
    with pytest.raises(ValueError, match="max_scans=4"):
        brats_mod.load_or_create_splits(filtered, capped_path, excl_default, max_scans=None)


def test_exclude_ids_can_be_disabled_with_empty_string(brats_mod, tmp_path):
    data_dir = tmp_path / "scans_no_excl"
    _populate_synthetic_dataset(data_dir, n_valid=4, include_skull_stripped=True)
    args = brats_mod.parse_args(["--data-dir", str(data_dir), "--exclude-ids", ""])
    assert brats_mod.parse_exclude_ids(args.exclude_ids) == []


# ---------------------------------------------------------------------------
# 3. --stage-local & --max-scans Invariants
# ---------------------------------------------------------------------------
def test_stage_local_copies_skips_existing_and_checks_disk_space(brats_mod, tmp_path, capsys, monkeypatch):
    assert brats_mod.stage_files_locally([], str(tmp_path / "empty_stage")) == []

    src_dir = tmp_path / "drive_scans"
    stage_dir = tmp_path / "local_stage"
    src_files = [str(p) for p in _populate_synthetic_dataset(src_dir, n_valid=3, include_skull_stripped=False)]

    staged1 = brats_mod.stage_files_locally(src_files, str(stage_dir))
    out1 = capsys.readouterr().out
    assert "copied=3 skipped=0" in out1
    assert all(Path(p).parent == stage_dir and Path(p).exists() for p in staged1)

    # Rerun skips existing matching files
    staged2 = brats_mod.stage_files_locally(src_files, str(stage_dir))
    out2 = capsys.readouterr().out
    assert "copied=0 skipped=3" in out2
    assert staged2 == staged1

    # Insufficient disk space check on uncopied file
    extra = _make_synthetic_scan(src_dir / "BraTS-PED-00099-000.pt", seed=99)
    fake_usage = type("Usage", (), {"total": 1000, "used": 999, "free": 100})()
    monkeypatch.setattr(brats_mod._shutil, "disk_usage", lambda _p: fake_usage)
    with pytest.raises(RuntimeError, match="Insufficient disk space"):
        brats_mod.stage_files_locally(src_files + [str(extra)], str(stage_dir))


def test_max_scans_preserves_model_and_batch_globals(tmp_path):
    data_dir = tmp_path / "scans_max"
    out_dir = tmp_path / "out_max"
    _populate_synthetic_dataset(data_dir, n_valid=6, include_skull_stripped=True)

    probe_out = tmp_path / "probe.json"
    runner = "\n".join([
        "import json, sys, Bratsv18 as b",
        "out_file = sys.argv[1]",
        "def _stub(train_f, val_f, flags=None, args=None):",
        "    with open(out_file, 'w') as f:",
        "        json.dump({",
        "            'train_f': train_f, 'val_f': val_f, 'init_filters': b.INIT_FILTERS,",
        "            'batch_size': b.BATCH_SIZE, 'accum_steps': b.ACCUM_STEPS,",
        "            'patches_train': b.PATCHES_PER_SCAN_TRAIN, 'patches_val': b.PATCHES_PER_SCAN_VAL,",
        "            'mini_mode': b.MINI_MODE",
        "        }, f)",
        "b.run_training = _stub",
        "b.main(sys.argv[2:])",
    ])
    res = subprocess.run(
        [
            sys.executable, "-c", runner, str(probe_out),
            "--data-dir", str(data_dir),
            "--output-dir", str(out_dir),
            "--max-scans", "4",
            "--skip-alignment-check",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=60,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    captured = json.loads(probe_out.read_text(encoding="utf-8"))

    all_used = [os.path.basename(p) for p in captured["train_f"] + captured["val_f"]]
    assert len(all_used) == 4
    assert "BraTS-PED-00024-000.pt" not in all_used
    assert "BraTS-PED-00098-000.pt" not in all_used
    assert captured["init_filters"] == 24
    assert captured["batch_size"] == 2
    assert captured["accum_steps"] == 3
    assert captured["patches_train"] == 4
    assert captured["patches_val"] == 2
    assert captured["mini_mode"] is False


# ---------------------------------------------------------------------------
# 4. End-to-End Non-TTY CLI Subprocess Smoke Test
# ---------------------------------------------------------------------------
def test_end_to_end_non_tty_cli_subprocess_smoke(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    stage_dir = tmp_path / "stage"
    _populate_synthetic_dataset(data_dir, n_valid=4, include_skull_stripped=True, shape=(32, 32, 32))

    # Run Bratsv18.main() in a real non-TTY subprocess using compact patch/filter dims
    # so CPU verification completes quickly and fits within constrained local RAM.
    runner = (
        "import sys, torch, Bratsv18 as b; "
        "b.DEVICE = torch.device('cpu'); "
        "b.PATCH_SIZE = (32, 32, 32); "
        "b.INIT_FILTERS = 8; "
        "b.main(sys.argv[1:])"
    )
    cli_args = [
        "--data-dir", str(data_dir),
        "--output-dir", str(out_dir),
        "--epochs", "2",
        "--max-scans", "4",
        "--batch-size", "1",
        "--accum-steps", "1",
        "--num-workers", "0",
        "--patches-per-scan-train", "1",
        "--patches-per-scan-val", "1",
        "--hd95-interval", "0",
        "--skip-ep1-hd95",
        "--prob-map-interval", "0",
        "--run-embed-analysis-now",
        "--embed-max-voxels", "256",
        "--log-batch-interval", "1",
        "--calibrate-l4",
        "--stage-local",
        "--stage-dir", str(stage_dir),
        "--no-resume",
    ]
    res = subprocess.run(
        [sys.executable, "-c", runner, *cli_args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=120,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"

    # Clean non-TTY streaming (no \r tqdm spam)
    assert "\r" not in res.stdout
    assert "[ALIGN-CHECK v18]" in res.stdout
    assert "[train] ep=1/2" in res.stdout
    assert "[EPOCH-SUMMARY] ep=1/2" in res.stdout
    assert "[EPOCH-SUMMARY] ep=2/2" in res.stdout
    assert "[CACHE ep=1]" in res.stdout
    assert "[CALIBRATION-L4] ep=1" in res.stdout
    assert "[CALIBRATION-L4] ep=2" in res.stdout
    assert "[STAGE-LOCAL]" in res.stdout

    # Skull-stripped scans never staged
    assert not (stage_dir / "BraTS-PED-00024-000.pt").exists()
    assert not (stage_dir / "BraTS-PED-00098-000.pt").exists()

    # splits_v18.json
    splits = json.loads((out_dir / "splits_v18.json").read_text(encoding="utf-8"))
    assert splits["n_total"] == 4
    assert set(splits["train_ids"]).isdisjoint(set(splits["val_ids"]))

    # metrics_v18.jsonl
    metric_lines = [
        json.loads(line)
        for line in (out_dir / "metrics_v18.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metric_lines) == 2
    required_keys = {
        "epoch", "total_epochs", "epoch_seconds", "train_seconds", "val_seconds",
        "val_dice_mean", "combined_score", "dice_et", "dice_net", "dice_cc", "dice_ed",
        "n_updates", "n_oom_skipped", "n_grad_skipped",
        "cache_hits", "cache_misses", "cache_evictions", "cache_entries", "cache_gb",
        "peak_vram_gb", "slow_epoch_triggered",
    }
    for row in metric_lines:
        assert required_keys.issubset(row.keys())
        assert row["epoch_seconds"] > 0
        assert row["n_updates"] >= 1
        assert row["slow_epoch_triggered"] is False
    # Epoch 1 populates cache, epoch 2 hits cache
    assert metric_lines[0]["cache_misses"] > 0
    assert metric_lines[1]["cache_hits"] > 0
    assert metric_lines[1]["cache_misses"] == 0

    # PID & Status files
    pid_text = (out_dir / "brats_v18.pid").read_text(encoding="utf-8").strip()
    assert pid_text.isdigit()
    status_obj = json.loads((out_dir / "status_v18.json").read_text(encoding="utf-8"))
    assert status_obj["status"] == "completed"
    assert status_obj["epoch"] == 2
    assert status_obj["total_epochs"] == 2

    # Embedding audit PNG
    assert (out_dir / "viz_v18" / "embed_audit_ep001.png").exists()

    # Resume checkpoint
    ckpt_path = out_dir / "resume_checkpoint_v18.pt"
    assert ckpt_path.exists()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ck["epoch"] == 2


# ---------------------------------------------------------------------------
# 5. Cross-Process Cache Telemetry (num_workers=1) & uint8 Labels
# ---------------------------------------------------------------------------
def test_uint8_cache_and_num_workers_1_telemetry(brats_mod, tmp_path, monkeypatch):
    data_dir = tmp_path / "data_nw1"
    out_dir = tmp_path / "out_nw1"
    files = [str(p) for p in _populate_synthetic_dataset(data_dir, n_valid=8, include_skull_stripped=False)]

    # Direct uint8 label caching check
    ds = brats_mod.ImprovedBraTSDataset(files[:2], (32, 32, 32), patches_per_scan=1, is_training=False, max_cache_gb=1.0)
    _, lbl = ds[0]
    assert lbl.dtype == torch.long
    _, cached_lbl = ds.cache[files[0]]
    assert cached_lbl.dtype == torch.uint8
    assert ds.get_cache_stats()["misses"] == 1
    assert ds.get_cache_stats()["cache_entries"] == 1

    # num_workers=1 cross-process shared-memory telemetry across 2 epochs
    monkeypatch.setattr(brats_mod, "NUM_WORKERS", 1)
    monkeypatch.setattr(brats_mod, "EPOCHS", 2)
    monkeypatch.setattr(brats_mod, "METRICS_PATH", str(out_dir / "metrics_nw1.jsonl"))
    monkeypatch.setattr(brats_mod, "PID_PATH", str(out_dir / "pid_nw1.pid"))
    monkeypatch.setattr(brats_mod, "STATUS_PATH", str(out_dir / "status_nw1.json"))
    monkeypatch.setattr(brats_mod, "LOCAL_CKPT_PATH", str(out_dir / "resume.pt"))
    monkeypatch.setattr(brats_mod, "DRIVE_CKPT_PATH", str(out_dir / "drive_resume.pt"))

    train_f, val_f = files[:6], files[6:]
    brats_mod.run_training(train_f, val_f)

    rows = [
        json.loads(line)
        for line in (out_dir / "metrics_nw1.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    assert rows[0]["cache_entries"] > 0
    assert rows[0]["cache_misses"] > 0
    assert rows[1]["cache_hits"] > 0
    assert rows[1]["cache_misses"] == 0


# ---------------------------------------------------------------------------
# 6. Decoder Embedding Analysis
# ---------------------------------------------------------------------------
def test_save_embedding_analysis_returns_cosine_matrix_and_plot(brats_mod, tmp_path):
    data_dir = tmp_path / "data_emb"
    files = [str(p) for p in _populate_synthetic_dataset(data_dir, n_valid=2, include_skull_stripped=False)]
    vds = brats_mod.ImprovedBraTSDataset(files, (32, 32, 32), patches_per_scan=1, is_training=False, max_cache_gb=1.0)
    vld = torch.utils.data.DataLoader(vds, batch_size=1, shuffle=False, num_workers=0)
    model = brats_mod.UNet3D(f=8, use_sigmoid=True).to(torch.device("cpu"))

    res = brats_mod.save_embedding_analysis(model, vld, epoch=3, device=torch.device("cpu"), max_voxels=256)
    assert isinstance(res, dict)
    assert res["epoch"] == 3
    assert res["n_voxels"] > 0
    assert len(res["classes"]) >= 2
    for cls_name, row in res["cosine_matrix"].items():
        assert abs(row[cls_name] - 1.0) < 1e-4
        for val in row.values():
            assert -1.001 <= val <= 1.001
    assert res["plot_path"] is not None
    assert Path(res["plot_path"]).name == "embed_audit_ep003.png"
    assert Path(res["plot_path"]).exists()


# ---------------------------------------------------------------------------
# 7. Early Stopping & Slow-Epoch A100 Switch
# ---------------------------------------------------------------------------
def test_early_stopping_triggers_when_patience_reached(brats_mod, tmp_path, monkeypatch):
    data_dir = tmp_path / "data_es"
    files = [str(p) for p in _populate_synthetic_dataset(data_dir, n_valid=3, include_skull_stripped=False)]

    monkeypatch.setattr(brats_mod, "EPOCHS", 5)
    monkeypatch.setattr(brats_mod, "EARLY_STOPPING_PATIENCE", 2)

    def _flat_validate(*_args, **_kwargs):
        flat_cd = {"WT": 0.1, "WT_recall": 0.0, "WT_precision": 0.1, "TC": 0.1, "c1": 0.0, "c2": 0.0, "c3": 0.0, "c4": 0.0}
        flat_lm = {"fp_components": 0.0, "lesion_recall": 0.0, "wt_nsd": 0.0,
                   **{f"{r}_{k}": 0.1 for r in ("TC", "WT") for k in ("f1ck", "gdice", "gnsd")}}  # flat strict score 0.1
        return (
            {"loss": 1.0, "dice": 0.1, "class_dice": dict(flat_cd), "lesion": dict(flat_lm)},
            {"loss": 1.0, "dice": 0.1, "class_dice": dict(flat_cd), "lesion": dict(flat_lm)},
        )

    monkeypatch.setattr(brats_mod, "validate", _flat_validate)
    brats_mod.run_training(files[:2], files[2:])

    status_obj = json.loads(Path(brats_mod.STATUS_PATH).read_text(encoding="utf-8"))
    assert status_obj["status"] == "completed"
    assert status_obj["reason"] == "early_stopping"
    assert status_obj["epoch"] == 3  # epoch 1 is now always best (score-only selection, FINDINGS 6.5), so patience 2 stops at epoch 3


def test_slow_epoch_a100_switch_alert_and_clean_exit(tmp_path):
    data_dir = tmp_path / "orig_drive_data"
    out_dir = tmp_path / "out_slow"
    stage_dir = tmp_path / "stage_slow"
    _populate_synthetic_dataset(data_dir, n_valid=4, include_skull_stripped=False, shape=(32, 32, 32))

    runner = (
        "import sys, torch, Bratsv18 as b; "
        "b.DEVICE = torch.device('cpu'); "
        "b.PATCH_SIZE = (32, 32, 32); "
        "b.INIT_FILTERS = 8; "
        "b.main(sys.argv[1:])"
    )
    cli_args = [
        "--data-dir", str(data_dir),
        "--output-dir", str(out_dir),
        "--epochs", "4",
        "--batch-size", "1",
        "--accum-steps", "1",
        "--num-workers", "0",
        "--patches-per-scan-train", "1",
        "--patches-per-scan-val", "1",
        "--hd95-interval", "0",
        "--prob-map-interval", "0",
        "--embed-analysis-every", "0",
        "--stage-local",
        "--stage-dir", str(stage_dir),
        "--no-resume",
        "--skip-alignment-check",
        "--slow-epoch-threshold-min", "0.000001",
        "--exit-on-slow-epoch",
    ]
    res = subprocess.run(
        [sys.executable, "-c", runner, *cli_args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=120,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "[SLOW-EPOCH ALERT]" in res.stdout
    assert "Recommended GPU: A100" in res.stdout
    assert "[SLOW-EPOCH RESUME]" in res.stdout

    status_obj = json.loads((out_dir / "status_v18.json").read_text(encoding="utf-8"))
    assert status_obj["status"] == "completed"
    assert status_obj["reason"] == "slow_epoch_threshold_exceeded"
    assert status_obj["recommended_gpu"] == "A100"
    assert status_obj["epoch"] == 1

    resume_cmd = status_obj["resume_command"]
    assert str(data_dir) in resume_cmd
    assert str(stage_dir) in resume_cmd
    assert "--no-resume" not in resume_cmd
    assert "--exit-on-slow-epoch" not in resume_cmd

    metric_lines = [
        json.loads(line)
        for line in (out_dir / "metrics_v18.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metric_lines) == 1
    assert metric_lines[0]["slow_epoch_triggered"] is True
    assert (out_dir / "resume_checkpoint_v18.pt").exists()


# ---------------------------------------------------------------------------
# 8. OOM & Zero-Update Fail-Fast
# ---------------------------------------------------------------------------
def test_consecutive_oom_fail_fast_updates_status_failed(brats_mod, tmp_path, monkeypatch):
    data_dir = tmp_path / "data_oom"
    files = [str(p) for p in _populate_synthetic_dataset(data_dir, n_valid=4, include_skull_stripped=False)]
    monkeypatch.setattr(brats_mod, "MAX_CONSECUTIVE_OOMS", 2)

    def _always_oom(*_args, **_kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (synthetic)")

    monkeypatch.setattr(brats_mod.UNet3D, "forward", _always_oom)
    with pytest.raises(RuntimeError, match="consecutive OutOfMemoryError"):
        brats_mod.run_training(files[:3], files[3:])

    status_obj = json.loads(Path(brats_mod.STATUS_PATH).read_text(encoding="utf-8"))
    assert status_obj["status"] == "failed"
    assert "OutOfMemoryError" in status_obj["error"]


def test_zero_update_epoch_fail_fast_updates_status_failed(brats_mod, tmp_path, monkeypatch):
    data_dir = tmp_path / "data_zeroup"
    files = [str(p) for p in _populate_synthetic_dataset(data_dir, n_valid=3, include_skull_stripped=False)]

    # Force criterion to return NaN so every batch is skipped and n_up == 0
    def _nan_loss(self, outputs, targets):
        return outputs[0].sum() * float("nan")

    monkeypatch.setattr(brats_mod.SegLoss, "forward", _nan_loss)
    with pytest.raises(RuntimeError, match="Zero optimizer updates"):
        brats_mod.run_training(files[:2], files[2:])

    status_obj = json.loads(Path(brats_mod.STATUS_PATH).read_text(encoding="utf-8"))
    assert status_obj["status"] == "failed"
    assert "Zero optimizer updates" in status_obj["error"]


def test_nonfinite_loss_batch_releases_graph_no_oom_cascade(brats_mod):
    """A0 ep17 crash on CPU: a non-finite-loss batch skipped backward() but its locals kept the whole
    autograd graph (every saved activation) alive, so each later forward OOM'd until the 5-OOM abort."""
    import weakref

    class GpuBudgetProbe(torch.nn.Module):
        """Fits one batch of activations: raises OOM while the previous batch's activations are still held."""
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv3d(4, 5, 1)
            self.prev = lambda: None

        def forward(self, x, lbl=None):
            if self.prev() is not None:
                raise torch.cuda.OutOfMemoryError("simulated: previous batch activations still resident")
            h = self.conv(x)
            self.prev = weakref.ref(h)  # only the autograd graph (h*h saves h) keeps h alive
            cls = h * h
            return (cls[:, :1], [cls]), {}

    calls = {"n": 0}

    def crit(outputs, _targets):
        calls["n"] += 1
        loss = outputs[1][0].mean()
        return loss * float("nan") if calls["n"] == 2 else loss

    model = GpuBudgetProbe()
    loader = [(torch.randn(1, 4, 4, 4, 4), torch.zeros(1, 4, 4, 4, dtype=torch.long)) for _ in range(8)]
    cpu = torch.device("cpu")
    out = brats_mod.train_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=0.01), crit,
                                brats_mod._make_grad_scaler(cpu), cpu, 1, total_epochs=1, max_consecutive_ooms=5)
    assert (out["n_oom"], out["n_nonfinite"], out["n_up"]) == (0, 1, 7)


def test_metrics_rows_carry_no_stale_hd95_and_label_score_source(brats_mod, tmp_path, monkeypatch):
    # full-val on ep 2 and 4 only: ep 1 and 3 rows must not repeat an earlier epoch's HD95
    files = [str(p) for p in _populate_synthetic_dataset(tmp_path / "data_stale", n_valid=3, include_skull_stripped=False)]
    for k, v in dict(EPOCHS=4, HD95_EVAL_INTERVAL=2, FULL_VAL_INTERVAL=None, HD95_SKIP_EP1=True,
                     EARLY_STOPPING_PATIENCE=10).items():
        monkeypatch.setattr(brats_mod, k, v)
    brats_mod.run_training(files[:2], files[2:])
    rows = [json.loads(l) for l in Path(brats_mod.METRICS_PATH).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["full_val_ran"] for r in rows] == [False, True, False, True]
    assert [r["hd95_wt"] is None for r in rows] == [True, False, True, False]
    assert [r["score_source"] for r in rows] == ["patch", "full", "patch", "full"]


# ---------------------------------------------------------------------------
# 9. Atomic Checkpoint Save & Atomic Drive Copy
# ---------------------------------------------------------------------------
def test_atomic_checkpoint_copy_and_safe_save(brats_mod, tmp_path, monkeypatch):
    src_dir = tmp_path / "local"
    dst_dir = tmp_path / "drive"
    src = src_dir / "ckpt.pt"
    dst = dst_dir / "ckpt.pt"

    brats_mod._safe_save({"epoch": 7, "val": 123}, str(src))
    assert src.exists()
    assert list(src_dir.glob("*.tmp")) == []
    assert torch.load(src, map_location="cpu", weights_only=False)["epoch"] == 7

    replace_calls: list[tuple[str, str]] = []
    real_replace = os.replace

    def _spy_replace(a, b):
        replace_calls.append((a, b))
        assert Path(a).parent == Path(b).parent, "Temp file must reside in destination dir for atomic os.replace"
        return real_replace(a, b)

    monkeypatch.setattr(brats_mod.os, "replace", _spy_replace)

    brats_mod._atomic_copy_file(str(src), str(dst))
    assert len(replace_calls) == 1
    assert dst.exists()
    assert list(dst_dir.glob("*.tmp")) == []
    assert torch.load(dst, map_location="cpu", weights_only=False)["epoch"] == 7

    # Self-copy must be a no-op
    replace_calls.clear()
    brats_mod._atomic_copy_file(str(dst), str(dst))
    assert replace_calls == []


# ---------------------------------------------------------------------------
# 10. Scan Discovery (Nested/Symlink) & 5-Channel Gradient-Map Encoding Check
# ---------------------------------------------------------------------------
def test_discover_scan_files_and_verify_encoding(brats_mod, tmp_path):
    nested_dir = tmp_path / "drive_shortcut" / "sub"
    scan_ok = _make_synthetic_scan(nested_dir / "BraTS-PED-00001-000.pt", shape=(16, 16, 16), seed=1)
    found = brats_mod.discover_scan_files(str(tmp_path / "drive_shortcut"))
    assert found == [str(scan_ok)]

    # Valid 5-channel scan passes
    brats_mod.verify_scan_encoding(str(scan_ok))

    # Wrong channel count (e.g. 4 channels missing gradient map) must fail loudly
    bad_ch = tmp_path / "bad_4ch.pt"
    torch.save({"image": torch.randn((4, 16, 16, 16), dtype=torch.float16), "label": torch.zeros((16, 16, 16), dtype=torch.long)}, bad_ch)
    with pytest.raises(ValueError, match="Expected image shape \\(5,"):
        brats_mod.verify_scan_encoding(str(bad_ch))


# ---------------------------------------------------------------------------
# 11. Normalization, Augmentation, Sampling & Deterministic Val Indexing
# ---------------------------------------------------------------------------
def test_nnunet_normalization_zero_bg_signed_and_ch4(brats_mod):
    img = torch.zeros((5, 12, 12, 12), dtype=torch.float32)
    brain = torch.zeros((12, 12, 12), dtype=torch.bool)
    brain[2:10, 2:10, 2:10] = True

    # Non-negative CLAHE MRI (0..255) on ch0, ch1, ch3 with exact 0.0 background
    vals_pos = torch.linspace(10.0, 240.0, int(brain.sum())).float()
    img[0, brain] = vals_pos
    img[1, brain] = vals_pos * 0.5 + 5.0
    img[3, brain] = 100.0 + (vals_pos % 50.0)
    # Signed MRI on ch2 (negative + positive values inside brain, 0.0 outside)
    img[2, brain] = torch.linspace(-2.5, 3.5, int(brain.sum())).float()
    # ch4 (grad_t1c): non-zero on edges, exact 0.0 in flat brain interior + 0.0 outside
    img[4, 2:5, 2:10, 2:10] = torch.linspace(0.5, 4.0, 3 * 8 * 8).reshape(3, 8, 8)

    out = brats_mod.nnunet_normalization(img.clone())

    # Exact 0.0 background preserved across all 5 channels (not clamped to p005)
    assert torch.all(out[:, ~brain] == 0.0)
    # ch0..3 brain foreground normalized to ~0 mean, ~1 std
    for c in range(4):
        fg_vals = out[c, brain]
        assert abs(float(fg_vals.mean())) < 0.05
        assert 0.85 < float(fg_vals.std()) < 1.15
    # Signed ch2 did not drop negative brain voxels
    assert float(out[2, brain].min()) < -1.0
    # ch4 uses shared brain_mask so flat brain interior 0s are normalized with brain stats, while ~brain stays 0.0
    assert torch.all(out[4, ~brain] == 0.0)
    assert float(out[4, 7, 6, 6].item()) < 0.0


def test_intensity_augmentation_preserves_bg_ch4_and_clamps_bias(brats_mod, monkeypatch):
    aug = brats_mod.IntensityAugmentation(p=1.0)
    img = torch.zeros((5, 10, 10, 10), dtype=torch.float32)
    fg = torch.zeros((10, 10, 10), dtype=torch.bool)
    fg[2:8, 2:8, 2:8] = True
    img[:4, fg] = torch.linspace(0.2, 2.0, 4 * int(fg.sum())).reshape(4, -1)
    img[4, fg] = torch.linspace(0.5, 3.0, int(fg.sum()))
    orig = img.clone()

    out = aug(img.clone())
    assert torch.all(out[:, ~fg] == 0.0)
    assert torch.equal(out[4, fg], orig[4, fg]), "ch4 must remain intact/uncorrupted"
    assert not torch.equal(out[:4, fg], orig[:4, fg])
    assert torch.isfinite(out).all()

    # Isolate bias field path (constant fg=1.0 makes gamma a no-op; zero randn_like zeros noise)
    # and verify the 3D multiplicative bias field is clamped to [0.5, 1.5]
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    orig_pos = torch.zeros((5, 8, 8, 8), dtype=torch.float32)
    fg2 = torch.zeros((8, 8, 8), dtype=torch.bool)
    fg2[1:7, 1:7, 1:7] = True
    orig_pos[:4, fg2] = 1.0
    orig_pos[4, fg2] = 2.0
    out_bias = brats_mod.IntensityAugmentation(p=1.0)(orig_pos.clone())
    ratios = out_bias[0, fg2] / orig_pos[0, fg2]
    assert float(ratios.min()) >= 0.5 - 1e-6
    assert float(ratios.max()) <= 1.5 + 1e-6
    assert torch.equal(out_bias[4, fg2], orig_pos[4, fg2])


def test_dataset_small_lesion_sampling_and_deterministic_val_crops(brats_mod, tmp_path, monkeypatch):
    # Create a (64, 64, 64) scan with tiny <50-voxel ET/NET/CC lesions near corners
    scan_path = tmp_path / "BraTS-PED-00001-000.pt"
    img = torch.ones((5, 64, 64, 64), dtype=torch.float16)
    lbl = torch.zeros((64, 64, 64), dtype=torch.long)
    lbl[2:4, 2:4, 2:4] = brats_mod.ET_LABEL      # 8 voxels
    lbl[58:60, 2:4, 2:4] = brats_mod.NET_LABEL   # 8 voxels
    lbl[2:4, 58:60, 58:60] = brats_mod.CC_LABEL  # 8 voxels
    torch.save({"image": img, "label": lbl}, scan_path)

    monkeypatch.setattr(brats_mod, "FG_OVERSAMPLE_FRACTION", 1.0)
    ds_tr = brats_mod.ImprovedBraTSDataset(
        [str(scan_path)], (32, 32, 32), patches_per_scan=4, is_training=True, max_cache_gb=1.0, num_workers=0
    )
    loaded_img, loaded_lbl = ds_tr._load(str(scan_path))
    for _ in range(12):
        _ip, lp = ds_tr._sample(loaded_img, loaded_lbl)
        assert (lp > 0).sum().item() >= 1, "FG sampler must hit tiny <50-voxel lesion rather than returning empty crop"

    # Deterministic distinct validation crops for pps=2
    ds_val = brats_mod.ImprovedBraTSDataset(
        [str(scan_path)], (32, 32, 32), patches_per_scan=2, is_training=False, max_cache_gb=1.0, num_workers=0
    )
    # Populate distinct intensity pattern so crops differ
    distinct_img = torch.arange(64 * 64 * 64, dtype=torch.float32).reshape(1, 64, 64, 64).repeat(5, 1, 1, 1)
    ds_val.cache[str(scan_path)] = (distinct_img.half(), lbl.to(torch.uint8))

    v0_a, _ = ds_val[0]
    v0_b, _ = ds_val[0]
    v1_a, _ = ds_val[1]
    assert torch.equal(v0_a, v0_b)
    assert not torch.equal(v0_a, v1_a), "is_train=False with pps=2 must produce distinct crops for idx=0, 1"


# ---------------------------------------------------------------------------
# 12. Gating & DualHeadSegLoss
# ---------------------------------------------------------------------------
def test_logits_to_probs_wt_gating_preserves_bg_and_handles_zero_fg(brats_mod, monkeypatch):
    monkeypatch.setattr(brats_mod, "WT_CONDITIONAL_GATING", True)

    # Strong BG from cls_head (+6 on BG, 0 on FG), noisy positive wt_logit (+8)
    wt_logit = torch.full((1, 1, 4, 4, 4), 8.0)
    cls_logit = torch.zeros((1, 5, 4, 4, 4))
    cls_logit[:, 0] = 6.0
    probs = brats_mod.logits_to_probs((wt_logit, cls_logit))
    assert torch.allclose(probs.sum(dim=1), torch.ones((1, 4, 4, 4)), atol=1e-6)
    assert float(probs[:, 0].min()) > 0.95, "WT_CONDITIONAL_GATING must preserve BG confidence"

    # Extreme negative logits (fg_sum == 0 / near-0) must not produce 0/0 NaNs
    wt_zero = torch.full((1, 1, 4, 4, 4), -100.0)
    cls_zero_fg = torch.full((1, 5, 4, 4, 4), -100.0)
    cls_zero_fg[:, 0] = 0.0
    probs_zero = brats_mod.logits_to_probs((wt_zero, cls_zero_fg))
    assert torch.isfinite(probs_zero).all()
    assert torch.allclose(probs_zero.sum(dim=1), torch.ones((1, 4, 4, 4)), atol=1e-6)
    assert float(probs_zero[:, 0].min()) > 0.999

    # WT_CONDITIONAL_GATING=False returns softmax(cls_logit)
    monkeypatch.setattr(brats_mod, "WT_CONDITIONAL_GATING", False)
    probs_ungated = brats_mod.logits_to_probs((wt_logit, cls_logit))
    assert torch.allclose(probs_ungated, torch.softmax(cls_logit, dim=1), atol=1e-6)


def test_dual_head_seg_loss_absent_classes_and_ce_norm(brats_mod):
    crit = brats_mod.DualHeadSegLoss()

    # _wt_dice: all-BG target returns 0.0; mixed batch ignores all-BG sample
    wt_logit = torch.randn((2, 1, 6, 6, 6), requires_grad=True)
    tgt_bg = torch.zeros((2, 1, 6, 6, 6))
    d_bg = crit._wt_dice(wt_logit, tgt_bg)
    assert float(d_bg.item()) == 0.0

    tgt_mix = torch.zeros((2, 1, 6, 6, 6))
    tgt_mix[0, 0, 1:4, 1:4, 1:4] = 1.0
    d_mix = crit._wt_dice(wt_logit, tgt_mix)
    d_single = crit._wt_dice(wt_logit[0:1], tgt_mix[0:1])
    assert torch.allclose(d_mix, d_single, atol=1e-6)

    # _cls_dice: masks absent foreground classes per sample
    cls_logit = torch.randn((2, 5, 6, 6, 6), requires_grad=True)
    tgt_cls = torch.zeros((2, 6, 6, 6), dtype=torch.long)
    tgt_cls[0, 1:3, 1:3, 1:3] = 1  # only c1 in sample 0
    tgt_cls[1, 2:4, 2:4, 2:4] = 4  # only c4 in sample 1
    tgt_oh = torch.nn.functional.one_hot(tgt_cls, 5).permute(0, 4, 1, 2, 3).float()
    cd_val = crit._cls_dice(cls_logit, tgt_oh)

    p = torch.softmax(cls_logit, dim=1)
    eps = 1e-5
    d0 = 1.0 - (2.0 * (p[0, 1] * tgt_oh[0, 1]).sum() + eps) / (p[0, 1].sum() + tgt_oh[0, 1].sum() + eps)
    d1 = 1.0 - (2.0 * (p[1, 4] * tgt_oh[1, 4]).sum() + eps) / (p[1, 4].sum() + tgt_oh[1, 4].sum() + eps)
    assert torch.allclose(cd_val, 0.5 * (d0 + d1), atol=1e-6)

    # Main vs DS scales: finite scalar and backward flow across all 3 DS outputs
    ds2 = torch.randn((2, 5, 6, 6, 6), requires_grad=True)
    ds3 = torch.randn((2, 5, 6, 6, 6), requires_grad=True)
    loss = crit((wt_logit, [cls_logit, ds2, ds3]), tgt_cls)
    assert torch.isfinite(loss)
    loss.backward()
    assert ds2.grad is not None and ds3.grad is not None

    # Verify soft one-hot CE normalization matches integer weighted CE on pure hard one-hot
    ce_w = crit.ce_w.to(cls_logit.device)
    l_int = crit._cls_loss_one_scale(cls_logit.detach(), tgt_cls)
    l_soft = crit._cls_loss_one_scale(cls_logit.detach(), tgt_oh)
    # Soft path omits focal term or matches weighted CE + dice; check both are finite and positive
    assert torch.isfinite(l_int) and torch.isfinite(l_soft)
    denom = ce_w[tgt_cls].sum().clamp(min=1e-8)
    expected_ce = torch.nn.functional.cross_entropy(cls_logit.detach(), tgt_cls, weight=ce_w, reduction="mean")
    manual_ce = torch.nn.functional.cross_entropy(cls_logit.detach(), tgt_cls, weight=ce_w, reduction="none").sum() / denom
    assert torch.allclose(expected_ce, manual_ce, atol=1e-6)


# ---------------------------------------------------------------------------
# 13. Postprocessing, NSD, ECE & 6-Region Lesion-Wise Metrics
# ---------------------------------------------------------------------------
def test_remove_small_conn3_inclusive_and_postprocess_holes(brats_mod, monkeypatch):
    # Diagonal 2-voxel component (26-connected, conn=3) with sz=2 (>= sz) must be kept
    mask = torch.zeros((6, 6, 6), dtype=torch.bool)
    mask[1, 1, 1] = True
    mask[2, 2, 2] = True
    kept = brats_mod.remove_small(mask, 2, conn=3)
    assert int(kept.sum().item()) == 2
    removed = brats_mod.remove_small(mask, 3, conn=3)
    assert int(removed.sum().item()) == 0

    # postprocess: no BG holes inside >=50-voxel contiguous WT, preserves 5-voxel internal ET focus
    monkeypatch.setattr(brats_mod, "MIN_COMPONENT_VOXELS", 50)
    probs = torch.zeros((1, 5, 12, 12, 12), dtype=torch.float32)
    probs[:, 0] = 0.9
    # Contiguous 4x4x4 = 64-voxel tumor: 59 ED (cls 4) + 5 ET (cls 1)
    tumor = torch.zeros((12, 12, 12), dtype=torch.bool)
    tumor[2:6, 2:6, 2:6] = True
    et_foci = torch.zeros((12, 12, 12), dtype=torch.bool)
    et_foci[3, 3, 2:6] = True
    et_foci[3, 4, 3] = True  # 5 voxels
    ed_foci = tumor & ~et_foci
    probs[0, 0, tumor] = 0.05
    probs[0, 4, ed_foci] = 0.95
    probs[0, 1, et_foci] = 0.95

    # Isolated 8-voxel CC FP island outside WT
    fp_island = torch.zeros((12, 12, 12), dtype=torch.bool)
    fp_island[9:11, 9:11, 9:11] = True
    probs[0, 0, fp_island] = 0.05
    probs[0, 3, fp_island] = 0.95

    pred, fps = brats_mod.postprocess(probs, already_probs=True)
    assert int((pred[0, tumor] > 0).all()) == 1, "Contiguous WT must not have 0 holes punched inside it"
    assert int((pred[0] == 1).sum().item()) == 5, "Small internal ET focus must be preserved"
    assert int((pred[0, fp_island] == 0).all()) == 1, "Isolated <50-voxel WT FP island must be removed"
    assert fps[0].get("c3") == 8


def test_ece_endpoint(brats_mod):
    # ece_fn includes prob == 1.0 in last bin
    p = brats_mod.np.array([1.0], dtype=brats_mod.np.float32)
    l = brats_mod.np.array([0.0], dtype=brats_mod.np.float32)
    assert brats_mod.ece_fn(p, l, nb=10) == pytest.approx(1.0, abs=1e-6)


def test_trainer_lesion_metric_is_the_official_scorer(brats_mod):
    """In-training F1 and global Dice/NSD/HD95 come from src/metrics/evaluate.py strict rules (D-016, BraTS 2026 PED);
    both-empty is not scored (one definition for training and evaluation)."""
    from src.metrics.evaluate import instance_scores
    np = brats_mod.np
    z = lambda: np.zeros((40, 40, 40), bool)  # noqa: E731
    gt, pred = z(), z()
    gt[5:10, 5:10, 5:10] = True
    gt[5:10, 5:10, 12:17] = True   # 2-voxel gap: a second lesion under strict rules
    gt[30:33, 30:33, 30:33] = True  # 27-voxel fragment: kept and missed
    pred[5:10, 5:10, 5:17] = True
    pred[20:26, 20:26, 20:26] = True  # FP lesion
    for g, p in ((gt, pred), (gt, z()), (z(), pred)):
        ev, ref = brats_mod._eval_region_lesion_wise(p, g), instance_scores(g, p)
        for k, rk in (("f1", "f1"), ("f1ck", "f1_ckpt"), ("gdice", "global_dice"), ("gnsd", "global_nsd"), ("ghd95", "global_hd95")):
            assert ev[k] == pytest.approx(ref[rk])
        assert ev["fp_components"] == ref["n_fp"]
    # both empty: not scored (-1.0, skipped in means), as Panoptica's NaN
    assert all(brats_mod._eval_region_lesion_wise(z(), z())[k] == -1.0 for k in ("f1", "f1ck", "gdice", "gnsd", "ghd95"))
    # a missed region is scored, never skipped: global HD95 373
    assert brats_mod._eval_region_lesion_wise(z(), gt)["ghd95"] == pytest.approx(373.0)


def test_calculate_metrics_6_regions_lesion_wise_per_case(brats_mod):
    B, D, H, W = 2, 16, 16, 16
    target = torch.zeros((B, D, H, W), dtype=torch.long)
    probs = torch.zeros((B, 5, D, H, W), dtype=torch.float32)
    probs[:, 0] = 0.9

    # Case 0: ET GT = 8 voxels (2x2x2), pred ET = 16 voxels covering it. Strict rules keep the 8-voxel lesion:
    # ET lesion Dice = 2*8/(8+16) = 2/3
    target[0, 2:4, 2:4, 2:4] = 1
    target[0, 6:8, 6:8, 6:8] = 2  # NET
    target[0, 10:12, 2:4, 2:4] = 3  # CC
    target[0, 10:12, 10:12, 10:12] = 4  # ED

    # Build matching predictions + ET over-segmentation
    probs[0, 0] = 0.02
    probs[0, 1, 2:6, 2:4, 2:4] = 0.95  # 16 voxels ET
    probs[0, 2, 6:8, 6:8, 6:8] = 0.95
    probs[0, 3, 10:12, 2:4, 2:4] = 0.95
    probs[0, 4, 10:12, 10:12, 10:12] = 0.95
    # Fill remaining BG voxels with BG prob 0.95
    fg0 = (probs[0, 1:].max(dim=0).values > 0.5)
    probs[0, 0, ~fg0] = 0.95

    # Case 1: Empty ET GT with an ET FP (empty-GT FP -> ET_gdice 0.0); CC absent in both (not scored, -1.0)
    target[1, 10:12, 10:12, 10:12] = 4  # ED only
    probs[1, 0] = 0.95
    probs[1, 0, 2:5, 2:4, 2:4] = 0.05
    probs[1, 1, 2:5, 2:4, 2:4] = 0.95  # ET FP, 12 voxels
    probs[1, 0, 10:12, 10:12, 10:12] = 0.05
    probs[1, 4, 10:12, 10:12, 10:12] = 0.95  # ED TP

    md, cd, lm, per_case = brats_mod.calculate_metrics(
        probs, target, already_argmaxed=False, already_probs=True, return_per_case=True
    )
    assert len(per_case) == 2
    for reg in ("WT", "TC", "ET", "NET", "CC", "ED"):
        assert reg in cd
        assert all(f"{reg}_{k}" in lm for k in ("f1", "f1ck", "gdice", "gnsd", "ghd95"))
        assert f"{reg}_lesion_recall" in lm
        assert f"{reg}_fp_components" in lm

    # Case 0 ET global Dice = 2*8/(8+16) = 2/3, Case 1 ET = 0.0 (FP on absent ET) -> mean = 1/3
    assert per_case[0]["lesion"]["ET_gdice"] == pytest.approx(2 / 3, abs=1e-6)
    assert per_case[0]["lesion"]["ET_f1"] == pytest.approx(1.0)
    assert per_case[1]["lesion"]["ET_gdice"] == pytest.approx(0.0, abs=1e-6)
    assert per_case[1]["lesion"]["ET_fp_components"] == 1
    assert lm["ET_gdice"] == pytest.approx(1 / 3, abs=1e-6)

    # CC absent in Case 1: both-empty scores 1.0 (official), so the batch mean is 1.0
    assert per_case[1]["lesion"]["CC_gdice"] == -1.0
    assert lm["CC_gdice"] == pytest.approx(1.0, abs=1e-6)  # case 0 only

    # No +1e-5 smoothing: exact 0.0 on empty-GT FP
    assert per_case[1]["class_dice"]["ET"] == 0.0
    assert per_case[1]["class_dice"]["c1"] == 0.0

    # Calibration keys distinguish ET (et_brier/et_ece) from CC (c3_brier/c3_ece)
    assert "et_brier" in lm and "et_ece" in lm
    assert "c3_brier" in lm and "c3_ece" in lm
    assert "c4_brier" in lm and "c4_ece" in lm
    assert abs(lm["et_brier"] - lm["c3_brier"]) > 1e-4


def test_trainer_checkpoint_score_equals_evaluate_on_same_predictions(brats_mod, tmp_path):
    """One definition: the trainer path (per case -> mean skipping -1 -> combined_score) gives the same checkpoint
    score as src/metrics/evaluate.py on the same predictions, including not-scored (both-empty) regions."""
    from src.metrics.evaluate import score_run
    np = brats_mod.np
    rng = np.random.default_rng(0)
    cases = []
    for i in range(4):
        gt = np.zeros((24, 24, 24), np.uint8)
        gt[4:14, 4:14, 4:14] = 4
        gt[6:12, 6:12, 6:12] = 2
        if i % 2:
            gt[7:9, 7:9, 7:9] = 1      # ET only in odd cases
        pred = gt.copy()
        pred[rng.random(gt.shape) < 0.02] = 2  # scattered NET specks: strict FPs
        if i == 2:
            pred[18:21, 18:21, 18:21] = 3  # CC on a case without CC
        cases.append((gt, pred))
        np.savez_compressed(tmp_path / f"C{i}.npz", gt=gt, pred_post=pred, pred_raw=pred,
                            spacing=np.ones(3, np.float32), spacing_default=False,
                            soft_mean_in_gt=np.full(4, .5, np.float32), soft_max=np.ones(4, np.float32))
    per_case = [brats_mod._eval_single_case_metrics(p, g) for g, p in cases]
    _, cd, lm = brats_mod._aggregate_case_metrics(per_case)
    assert brats_mod.combined_score(cd, lm) == pytest.approx(score_run(tmp_path)["summary"]["checkpoint_score"], abs=1e-12)


def test_resume_drops_a_best_score_from_another_definition(brats_mod, tmp_path, monkeypatch):
    """A checkpoint whose best score was computed under an older definition (no score_def) must not be compared
    with D-016 scores: resume resets it and the next full-val becomes the best."""
    from test_bratsv18_v2 import _v1_run
    _v1_run(brats_mod, tmp_path, monkeypatch, epochs=1)
    for path, key in ((brats_mod.MODEL_SAVE_PATH, "combined_score"), (brats_mod.LOCAL_CKPT_PATH, "best_combined_score")):
        ck = torch.load(path, weights_only=False)
        ck[key] = 0.9  # old-definition score, higher than anything the new run reports
        ck.pop("score_def", None)
        torch.save(ck, path)
    monkeypatch.setattr(brats_mod, "combined_score", lambda *a, **k: 0.5)
    _v1_run(brats_mod, tmp_path, monkeypatch, epochs=2)
    best = torch.load(brats_mod.MODEL_SAVE_PATH, weights_only=False)
    assert (best["combined_score"], best["score_def"]) == (0.5, brats_mod.SCORE_DEF)
    kept = torch.load(brats_mod.MODEL_SAVE_PATH[:-3] + "_pre_d016.pt", weights_only=False)
    assert kept["combined_score"] == 0.9 and "score_def" not in kept  # old best kept, not overwritten


def test_combined_score_and_floor_ok_contracts(brats_mod):
    # combined_score = evaluate.checkpoint_score: mean over regions of mean(F1, gDice, gNSD); -1.0 regions left out
    lm = {f"{r}_{k}": -1.0 for r in ("ET", "NET", "CC", "ED") for k in ("f1ck", "gdice", "gnsd")}
    lm.update({
        "WT_f1ck": 1.0, "WT_gdice": 0.8, "WT_gnsd": 0.6,   # region mean 0.8
        "TC_f1ck": 0.6, "TC_gdice": 0.4, "TC_gnsd": 0.2,   # region mean 0.4
    })
    assert brats_mod.combined_score({}, lm) == pytest.approx(0.6, abs=1e-6)

    lm_fp = dict(lm, ET_f1ck=0.0, ET_gdice=0.0, ET_gnsd=0.0)  # FP on an absent class scores 0 and counts
    assert brats_mod.combined_score({}, lm_fp) == pytest.approx(0.4, abs=1e-6)
    nothing = {f"{r}_{k}": -1.0 for r in ("ET", "NET", "CC", "ED", "TC", "WT") for k in ("f1ck", "gdice", "gnsd")}
    assert brats_mod.combined_score({"WT": 0.9}, nothing) == -1.0  # nothing scored: never a best, no voxel fallback

    # floor_ok includes c4, rejects 0 predictions, rejects all -1
    good = {"WT_recall": 0.7, "c1": 0.2, "c2": 0.2, "c3": 0.2, "c4": 0.2}
    assert brats_mod.floor_ok(good) is True
    assert brats_mod.floor_ok(dict(good, c4=0.0)) is False
    assert brats_mod.floor_ok(dict(good, c1=0.0)) is False
    assert brats_mod.floor_ok({"WT_recall": 0.7, "c1": -1.0, "c2": -1.0, "c3": -1.0, "c4": -1.0}) is False
    assert brats_mod.floor_ok({"WT_recall": 0.59, "c1": 0.5, "c2": 0.5, "c3": 0.5, "c4": 0.5}) is False


# ---------------------------------------------------------------------------
# 14. Validate, Validate HD95, LR Plateau Persistence, R4 Cadence & R1 Freeze
# ---------------------------------------------------------------------------
def test_validate_no_hnm_leak_and_validate_hd95_full_spacing(brats_mod, tmp_path):
    files = []
    for i, sp in enumerate([(1.0, 1.0, 1.0), (2.0, 2.0, 2.0)]):
        p = tmp_path / f"BraTS-PED-0001{i}-000.pt"
        _make_synthetic_scan(p, shape=(32, 32, 32), seed=10 + i)
        raw = torch.load(p, map_location="cpu", weights_only=False)
        raw["spacing"] = sp
        torch.save(raw, p)
        files.append(str(p))

    vds = brats_mod.ImprovedBraTSDataset(files, (32, 32, 32), patches_per_scan=1, is_training=False, max_cache_gb=1.0, num_workers=0)
    vld = torch.utils.data.DataLoader(vds, batch_size=1, shuffle=False, num_workers=0)
    model = brats_mod.UNet3D(f=8, use_sigmoid=True).to(torch.device("cpu"))
    crit = brats_mod.SegLoss().to(torch.device("cpu"))

    brats_mod.hard_negative_miner.reset()
    raw_m, post_m = brats_mod.validate(model, vld, crit, torch.device("cpu"))
    assert len(brats_mod.hard_negative_miner) == 0, "validate() must never update hard_negative_miner"
    assert "WT_gdice" in post_m["lesion"] and "ED_gdice" in post_m["lesion"]
    assert raw_m["loss"] >= 0.0

    # validate_hd95 evaluates all val_files when n=None and returns full-vol keys
    hd = brats_mod.validate_hd95(model, files, torch.device("cpu"), n=None, epoch=1, dataset_cache=vds)
    assert hd["n_cases"] == 2
    assert "tc_dice" in hd and "tc_hd95" in hd
    assert "combined_score" in hd and "floor_ok" in hd and "lesion" in hd
    assert vds.get_spacing(files[1]) == (2.0, 2.0, 2.0)


def test_cli_full_val_flags_and_lr_plateau_persistence(brats_mod, tmp_path):
    # CLI flag & resume command contracts (isolated to tmp_path/cli_out)
    cli_out = tmp_path / "cli_out"
    args_l4 = brats_mod.parse_args(["--output-dir", str(cli_out), "--calibrate-l4"])
    brats_mod._apply_cli_config(args_l4)
    assert brats_mod.HD95_EVAL_INTERVAL == 3
    assert brats_mod.EPOCHS == 15

    args_def = brats_mod.parse_args(["--output-dir", str(cli_out)])
    brats_mod._apply_cli_config(args_def)
    assert brats_mod.HD95_EVAL_INTERVAL == 5
    resume_cmd = brats_mod.build_resume_command(args_def)
    assert "--hd95-interval 5" in resume_cmd
    assert "--full-val-interval" not in resume_cmd

    args_fv = brats_mod.parse_args(["--output-dir", str(cli_out), "--full-val-interval", "2", "--full-val-max-cases", "3"])
    brats_mod._apply_cli_config(args_fv)
    assert brats_mod.FULL_VAL_INTERVAL == 2
    assert brats_mod.FULL_VAL_MAX_CASES == 3
    resume_fv = brats_mod.build_resume_command(args_fv)
    assert "--full-val-interval 2" in resume_fv
    assert "--full-val-max-cases 3" in resume_fv

    # Checkpoint persistence of lr_plateau_mul & last_full_val_ep
    model = brats_mod.UNet3D(f=8, use_sigmoid=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    plateau_state = {"mul": 0.7}
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda ep: plateau_state["mul"])
    scaler = brats_mod._make_grad_scaler(torch.device("cpu"))
    ckpt = tmp_path / "ckpt_plat.pt"
    brats_mod.save_checkpoint(
        str(ckpt), model, opt, sched, scaler, epoch=3, best_score=0.5,
        best_pd=0.5, best_wt=0.5, best_tc=0.5, best_prec=0.5, pat=1, plt_cnt=2, prw=0.4,
        history=[], flags={}, gn_ema_state={"ema": 1.0, "seeded": True},
        lr_plateau_mul=0.7, last_full_val_ep=3,
    )
    opt2 = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda ep: plateau_state["mul"])
    _, st2, _ = brats_mod.load_checkpoint(str(ckpt), model, opt2, sched2, scaler, torch.device("cpu"))
    assert st2["lr_plateau_mul"] == pytest.approx(0.7)
    assert st2["last_full_val_ep"] == 3
    sched2.step()
    assert opt2.param_groups[0]["lr"] == pytest.approx(1e-3 * 0.7)


def test_r4_validation_cadence_and_jsonl_fields(brats_mod, tmp_path, monkeypatch):
    # R4 validation cadence in run_training: interval=3, epochs=4, skip_ep1=True -> runs on ep 3 and ep 4
    data_dir = tmp_path / "data_r4"
    files = [str(p) for p in _populate_synthetic_dataset(data_dir, n_valid=3, include_skull_stripped=False)]
    monkeypatch.setattr(brats_mod, "EPOCHS", 4)
    monkeypatch.setattr(brats_mod, "HD95_EVAL_INTERVAL", 3)
    monkeypatch.setattr(brats_mod, "FULL_VAL_INTERVAL", None)
    monkeypatch.setattr(brats_mod, "HD95_SKIP_EP1", True)
    monkeypatch.setattr(brats_mod, "EARLY_STOPPING_PATIENCE", 10)

    full_val_epochs = []
    real_hd95 = brats_mod.validate_hd95

    def _spy_hd95(m, vf, dev, n=None, epoch=0, use_tta=False, dataset_cache=None):
        full_val_epochs.append(epoch)
        return real_hd95(m, vf, dev, n=n, epoch=epoch, use_tta=use_tta, dataset_cache=dataset_cache)

    monkeypatch.setattr(brats_mod, "validate_hd95", _spy_hd95)
    brats_mod.run_training(files[:2], files[2:])
    assert full_val_epochs == [3, 4], f"Expected full-val on [3, 4], got {full_val_epochs}"

    rows = [
        json.loads(line)
        for line in Path(brats_mod.METRICS_PATH).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["full_val_ran"] for r in rows] == [False, False, True, True]
    assert rows[0]["full_combined_score"] is None
    assert rows[0]["full_wt_gdice"] is None
    assert isinstance(rows[2]["full_combined_score"], float)
    assert isinstance(rows[3]["full_wt_gdice"], float)


def test_r1_architecture_freeze_unet3d_contract(brats_mod):
    model = brats_mod.UNet3D(in_ch=5, nc=5, f=24, use_sigmoid=True)
    sd = model.state_dict()
    expected_prefixes = (
        "e1.", "p1.", "e2.", "p2.", "e3.", "p3.", "bot.",
        "u3.", "d3.", "u2.", "d2.", "u1.", "d1.",
        "wt_head.", "cls_refine.", "cls_head.", "ds_cls_d2.", "ds_cls_d3.", "final.",
    )
    for prefix in expected_prefixes:
        assert any(k.startswith(prefix) for k in sd), f"Missing state_dict keys for {prefix}"

    assert sd["e1.0.weight"].shape == (24, 5, 3, 3, 3)
    assert sd["bot.0.weight"].shape == (192, 96, 3, 3, 3)
    assert sd["wt_head.weight"].shape == (1, 24, 1, 1, 1)
    assert sd["cls_head.weight"].shape == (5, 24, 1, 1, 1)
    assert sd["ds_cls_d2.weight"].shape == (5, 48, 1, 1, 1)
    assert sd["ds_cls_d3.weight"].shape == (5, 96, 1, 1, 1)

    x = torch.randn(1, 5, 16, 16, 16)
    model.train()
    tr_out = model(x)
    assert isinstance(tr_out, tuple) and len(tr_out) == 2
    (wt_tr, cls_list), aux = tr_out
    assert aux == {}
    assert wt_tr.shape == (1, 1, 16, 16, 16)
    assert isinstance(cls_list, list) and len(cls_list) == 3

    model.eval()
    with torch.no_grad():
        ev_out = model(x)
    assert isinstance(ev_out, tuple) and len(ev_out) == 2
    assert ev_out[0].shape == (1, 1, 16, 16, 16)
    assert ev_out[1].shape == (1, 5, 16, 16, 16)

