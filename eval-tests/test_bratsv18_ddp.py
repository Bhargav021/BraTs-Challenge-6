"""Kaggle 2xT4 (DDP) path of Bratsv18 and the Kaggle launcher, replayed on CPU with gloo and 2 processes.

Every multi-process test has a timeout: a hang is a failure.
"""
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from test_bratsv18 import REPO_ROOT, _subprocess_env, brats_mod  # noqa: F401

HERE = Path(__file__).resolve().parent
LAUNCHER = REPO_ROOT / "scripts" / "kaggle" / "kaggle_train.py"


def _env(tmp_path):
    env = _subprocess_env(tmp_path)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "codebase"), str(REPO_ROOT), str(HERE)])
    env["OMP_NUM_THREADS"] = "1"
    return env


def _torchrun(tmp_path, script, *args, timeout=240):
    """2 CPU ranks under torchrun; returns (CompletedProcess, seconds). TimeoutExpired = hang = test failure."""
    t0 = time.monotonic()
    res = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", str(script), *map(str, args)],
        cwd=str(REPO_ROOT), env=_env(tmp_path), capture_output=True, text=True, timeout=timeout,
    )
    return res, time.monotonic() - t0


def _ranks(out_dir):
    return {r: json.loads((out_dir / f"rank{r}.json").read_text()) for r in (0, 1) if (out_dir / f"rank{r}.json").exists()}


def _load_launcher():
    spec = importlib.util.spec_from_file_location("kaggle_train", LAUNCHER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ── T1-T6: one rank's local failure becomes the same decision on every rank ─────────────────────────────────────
@pytest.mark.parametrize("scenario,want", [
    ("healthy", dict(n_up=4, n_oom=0, n_nonfinite=0, n_grad_skip=0)),
    ("nan0", dict(n_up=3, n_oom=0, n_nonfinite=1, n_grad_skip=0)),     # 2 ranks, ACCUM 2, 8 micro-batches
    ("nan1", dict(n_up=3, n_oom=0, n_nonfinite=1, n_grad_skip=0)),
    ("oomf1", dict(n_up=3, n_oom=1, n_nonfinite=0, n_grad_skip=0)),
    ("spike0", dict(n_up=3, n_oom=0, n_nonfinite=0, n_grad_skip=1)),
])
def test_ddp_rank_local_fault_skips_same_batch_on_every_rank(tmp_path, scenario, want):
    res, _ = _torchrun(tmp_path, HERE / "ddp_probe.py", scenario, tmp_path)
    assert res.returncode == 0, res.stderr[-3000:]
    r = _ranks(tmp_path)
    for rank in (0, 1):
        assert {k: r[rank][k] for k in want} == want, (rank, r[rank])
    assert r[0]["param_sha"] == r[1]["param_sha"]   # identical updates: no silent divergence
    if scenario == "healthy":   # epoch-end hand-off: rank 0's LR plateau and stop decision reach rank 1
        for rank in (0, 1):
            assert (r[rank]["stop"], r[rank]["lr"], r[rank]["mul"]) == (True, 1.234e-4, 0.7)


def test_ddp_consecutive_forward_ooms_abort_every_rank_without_hang(tmp_path):
    res, _ = _torchrun(tmp_path, HERE / "ddp_probe.py", "oomf0x5", tmp_path, timeout=180)
    assert res.returncode != 0
    r = _ranks(tmp_path)
    for rank in (0, 1):
        assert "5 consecutive OutOfMemoryError" in r[rank]["error"], r[rank]


def test_ddp_backward_oom_is_fatal_and_fails_fast(tmp_path):
    """A rank that OOMs inside backward cannot join the gradient all-reduce: abort the job, never hang."""
    res, secs = _torchrun(tmp_path, HERE / "ddp_probe.py", "oomb1", tmp_path, timeout=180)
    assert res.returncode != 0
    assert "backward OOM" in _ranks(tmp_path)[1]["error"]
    assert secs < 150


# ── T7: sampler — fixed per-rank case shards, so each rank's RAM cache holds only its own cases ────────────────
@pytest.mark.parametrize("n_cases", [220, 7])
def test_shard_sampler_disjoint_case_shards_equal_length(brats_mod, n_cases):
    pps, world = 4, 2
    s = [brats_mod._ShardSampler(n_cases, pps, r, world) for r in range(world)]
    cases = [{i // pps for i in sm} for sm in s]
    assert len(s[0]) == len(s[1]) == -(-n_cases // world) * pps          # equal batch count on every rank
    assert cases[0] | cases[1] == set(range(n_cases))
    assert len(cases[0] & cases[1]) <= n_cases % world                    # only the padding case repeats
    for sm in s:
        e1 = list(sm)
        sm.set_epoch(1)
        e2 = list(sm)
        assert sorted(e1) == sorted(e2) and e1 != e2                     # same shard, new order each epoch
        assert set(e1) == {c * pps + k for c in {i // pps for i in e1} for k in range(pps)}   # all patches of a case


# ── T8: batch layout change at resume is logged; an effective-batch change is refused ─────────────────────────
def test_batch_layout_note(brats_mod, monkeypatch):
    for k, v in dict(BATCH_SIZE=1, ACCUM_STEPS=3, WORLD=2).items():
        monkeypatch.setattr(brats_mod, k, v)
    assert brats_mod._batch_layout_note({"batch_size": 2, "accum_steps": 3}) == \
        "[RESUME] batch layout 2x3 (world 1) → 1x3 (world 2), effective batch 6 → 6"
    assert brats_mod._batch_layout_note({"batch_size": 1, "accum_steps": 3, "world_size": 2}) is None
    assert brats_mod._batch_layout_note(None) is None
    monkeypatch.setattr(brats_mod, "WORLD", 1)
    with pytest.raises(ValueError, match="effective batch 6 → 3"):
        brats_mod._batch_layout_note({"batch_size": 2, "accum_steps": 3})


# ── T9: Kaggle config = the Colab A0 arm with the 2xT4 batch layout ────────────────────────────────────────────
def test_kaggle_a0_config_matches_colab_arm(brats_mod, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    k = brats_mod.parse_args(["--config", "configs/a0_kaggle.yaml"])
    c = brats_mod.parse_args(["--config", "configs/a0_cache_v2.yaml"])
    assert k.output_dir == "/kaggle/working/a0_cache_v2" and not k.stage_local
    assert (k.batch_size, k.accum_steps, k.num_workers, k.epochs) == (1, 3, 1, c.epochs)
    assert k.batch_size * k.accum_steps * 2 == c.batch_size * c.accum_steps
    assert (k.cache, k.grad_channels, k.clahe_mods, k.splits_file) == (c.cache, c.grad_channels, c.clahe_mods, c.splits_file)
    brats_mod._apply_cli_config(k)
    assert brats_mod.LOCAL_CKPT_PATH == "/kaggle/working/a0_cache_v2/resume_checkpoint_v18.pt"   # no /content fallback


# ── T10: launcher copy step — read-only /kaggle/input run folder into a writable /kaggle/working ───────────────
def _fake_run(d, last_epoch):
    d.mkdir(parents=True)
    (d / "resume_checkpoint_v18.pt").write_bytes(b"x" * 4096)
    (d / "best_brats_v18.pt").write_bytes(b"b" * 2048)
    (d / "metrics_v18.jsonl").write_text("".join(json.dumps({"epoch": e}) + "\n" for e in range(1, last_epoch + 1)))
    (d / "run_config.json").write_text(json.dumps({"args": {"batch_size": 2, "accum_steps": 3}}))
    (d / "train.log").write_text("old session\n")
    (d / "status_v18.json").write_text("{}")
    return d


def _read_only(root):
    for p in sorted(Path(root).rglob("*"), reverse=True):
        p.chmod(stat.S_IREAD | (stat.S_IEXEC if p.is_dir() else 0))


def test_stage_resume_copies_newest_run_writable(tmp_path):
    kt = _load_launcher()
    _fake_run(tmp_path / "in" / "a0-colab-ckpt", 16)
    newest = _fake_run(tmp_path / "in" / "a0-kaggle-s1" / "a0_cache_v2", 40)
    _read_only(tmp_path / "in")
    out = tmp_path / "working" / "a0_cache_v2"
    try:
        assert Path(kt.stage_resume(tmp_path / "in", out)) == newest
        assert sorted(p.name for p in out.iterdir()) == sorted(
            ["resume_checkpoint_v18.pt", "best_brats_v18.pt", "metrics_v18.jsonl", "run_config.json", "train.log"])
        assert all(os.access(p, os.W_OK) for p in out.iterdir())          # trainer appends and replaces these
        assert len((out / "metrics_v18.jsonl").read_text().splitlines()) == 40
        assert kt.stage_resume(tmp_path / "in", out) is None              # never clobbers a working run
    finally:
        for p in (tmp_path / "in").rglob("*"):
            p.chmod(0o755)


def test_stage_resume_ignores_other_runs_state(tmp_path):
    kt = _load_launcher()
    a0 = _fake_run(tmp_path / "in" / "a0-state" / "a0_cache_v2", 40)          # newer, but another arm
    (a0 / "run_config.json").write_text(json.dumps({"args": {"config": "configs/a0_kaggle.yaml"}}))
    b0 = _fake_run(tmp_path / "in" / "b0-state" / "b0", 5)
    (b0 / "run_config.json").write_text(json.dumps({"args": {"config": "configs/b0_kaggle.yaml"}}))
    assert Path(kt.stage_resume(tmp_path / "in", tmp_path / "w1", config="configs/b0_kaggle.yaml")) == b0
    (b0 / "run_config.json").unlink()
    assert kt.stage_resume(tmp_path / "in", tmp_path / "w2", config="configs/b0_kaggle.yaml") is None   # fresh B0 start
    assert kt.CONFIG == "configs/b0_kaggle.yaml" and kt.OUT == "/kaggle/working/b0"


def test_stage_resume_without_state_is_fresh_start(tmp_path):
    kt = _load_launcher()
    (tmp_path / "in" / "cache").mkdir(parents=True)
    assert kt.stage_resume(tmp_path / "in", tmp_path / "out") is None


def test_find_cache_dir(tmp_path):
    kt = _load_launcher()
    d = tmp_path / "in" / "brats-cache-v2-a0"
    d.mkdir(parents=True)
    for i in range(3):
        (d / f"BraTS-PED-{i:05d}-000.pt").write_bytes(b"0")
    assert Path(kt.find_cache_dir(tmp_path / "in")) == d
    with pytest.raises(SystemExit):
        kt.find_cache_dir(tmp_path / "empty")


# ── T11-T12: end to end through main() on 2 ranks (gloo), tiny cache v2 ────────────────────────────────────────
RUNNER = """
import os, sys, torch
import Bratsv18 as b
b.DEVICE = torch.device("cpu"); b.PATCH_SIZE = (32, 32, 32); b.INIT_FILTERS = 8; b.B0_INIT_FILTERS = 8
if os.environ.get("PIN_SCORE"):
    b.combined_score = lambda *a, **k: float(os.environ["PIN_SCORE"])
if os.environ.get("NAN_RANK") == os.environ.get("RANK"):
    _f, _n = b.SegLoss.forward, [0]
    def _nan_once(self, o, t):
        _n[0] += 1
        return _f(self, o, t) * (float("nan") if _n[0] == 2 else 1.0)
    b.SegLoss.forward = _nan_once
if __name__ == "__main__":   # spawn DataLoader workers re-run this script as __mp_main__ (src/train.py has the same guard)
    b.main(sys.argv[1:])
"""


def _argv(v2_cache, out, epochs, batch, accum, *extra):
    return ["--cache", "v2", "--data-dir", v2_cache["base"], "--splits-file", v2_cache["splits"],
            "--output-dir", out, "--epochs", epochs, "--batch-size", batch, "--accum-steps", accum,
            "--num-workers", "0", "--patches-per-scan-train", "2", "--patches-per-scan-val", "1",
            "--hd95-interval", "1", "--prob-map-interval", "1", "--snapshot-every", "1",
            "--skip-alignment-check", *extra]


def _runner(tmp_path):
    p = tmp_path / "runner.py"
    p.write_text(RUNNER)
    return p


def _model_keys(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return list(ck.get("model_state_dict", ck.get("model")))


@pytest.mark.parametrize("recipe", ["v18", "b0"])
def test_ddp_main_two_ranks_rank0_owns_logs_and_checkpoints(tmp_path, v2_cache, brats_mod, recipe):
    out = tmp_path / "out"
    env_extra = {"NAN_RANK": "1"}
    os.environ.update(env_extra)
    try:
        argv = [a for a in _argv(v2_cache, out, 2, 1, 2, "--recipe", recipe) if a != "--skip-alignment-check"]
        argv[argv.index("--num-workers") + 1] = "1"   # as on Kaggle: startup self-check, 1 spawn worker per rank
        res, _ = _torchrun(tmp_path, _runner(tmp_path), *argv, timeout=300)
    finally:
        os.environ.pop("NAN_RANK")
    assert res.returncode == 0, res.stderr[-4000:]
    log = (out / "train.log").read_text()
    assert log.count("SESSION START") == 1 and log.count("[EPOCH-SUMMARY]") == 2      # rank 1 writes nothing
    assert "[NONFINITE-LOSS]" in log and "ranks=[1]" in log
    rows = [json.loads(l) for l in (out / "metrics_v18.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2] and rows[0]["n_nonfinite_skipped"] == 1
    assert log.count("[ACT]") == 2 and log.count("[CONFUSION]") == 2 and all(r["act_max"] > 0 for r in rows)
    assert all(len(r["confusion"]) == 5 for r in rows)                                # hd95-interval 1: full-val every epoch
    for f in ("best_brats_v18.pt", "resume_checkpoint_v18.pt", "snapshots/ep002.pt"):
        keys = _model_keys(out / f)
        assert keys and not any(k.startswith("module.") for k in keys), f           # Colab + infer.py compatible
    from src.models.plain_unet import PlainUNet
    m = brats_mod.UNet3D(in_ch=4, f=8, use_sigmoid=True) if recipe == "v18" else PlainUNet(in_ch=4, f=8, patch=(32, 32, 32))
    m.load_state_dict(torch.load(out / "best_brats_v18.pt", weights_only=False)["model"], strict=True)
    assert json.loads((out / "status_v18.json").read_text())["status"] == "completed"
    assert json.loads((out / "run_config.json").read_text())["world_size"] == 2


def test_resume_colab_ckpt_on_kaggle_layout_continues_at_17(tmp_path, v2_cache):
    """Colab A0 (1 GPU, batch 2x3) epoch-16 state, read-only like /kaggle/input, copied by the launcher, resumed on
    2 ranks x batch 1 x 3: epoch 17 runs, the epoch-10 best stays, metrics append with no duplicate epoch."""
    colab = tmp_path / "colab_run"
    res = subprocess.run([sys.executable, str(_runner(tmp_path)), *map(str, _argv(v2_cache, colab, 1, 2, 3))],
                         cwd=str(REPO_ROOT), env=_env(tmp_path), capture_output=True, text=True, timeout=240)
    assert res.returncode == 0, res.stderr[-3000:]
    ck = torch.load(colab / "resume_checkpoint_v18.pt", weights_only=False)
    ck.update(epoch=16, best_combined_score=0.27315)  # score_def already current: written by this trainer
    torch.save(ck, colab / "resume_checkpoint_v18.pt")
    best = torch.load(colab / "best_brats_v18.pt", weights_only=False)
    best.update(epoch=10, combined_score=0.27315)
    torch.save(best, colab / "best_brats_v18.pt")
    row = json.loads((colab / "metrics_v18.jsonl").read_text().splitlines()[0])
    (colab / "metrics_v18.jsonl").write_text("".join(json.dumps({**row, "epoch": e}) + "\n" for e in range(1, 17)))

    src = tmp_path / "input" / "a0-colab-ckpt"
    shutil.copytree(colab, src)
    _read_only(tmp_path / "input")
    work = tmp_path / "working" / "a0_cache_v2"
    try:
        assert Path(_load_launcher().stage_resume(tmp_path / "input", work)) == src
        os.environ["PIN_SCORE"] = "0.1"     # every new score is worse than the epoch-10 best
        try:
            res, _ = _torchrun(tmp_path, _runner(tmp_path), *_argv(v2_cache, work, 17, 1, 3), timeout=300)
        finally:
            os.environ.pop("PIN_SCORE")
        assert res.returncode == 0, res.stderr[-4000:]
        epochs = [json.loads(l)["epoch"] for l in (work / "metrics_v18.jsonl").read_text().splitlines()]
        assert epochs == list(range(1, 18))
        ck = torch.load(work / "resume_checkpoint_v18.pt", weights_only=False)
        assert (ck["epoch"], ck["best_combined_score"]) == (17, 0.27315)
        best = torch.load(work / "best_brats_v18.pt", weights_only=False)
        assert (best["epoch"], best["combined_score"]) == (10, 0.27315)
        log = (work / "train.log").read_text()
        assert "Resumed ep=16" in log
        assert "[RESUME] batch layout 2x3 (world 1) → 1x3 (world 2), effective batch 6 → 6" in log
        assert "[EPOCH-SUMMARY] ep=17/17" in log and "best=0.273" in log
        assert json.loads((work / "status_v18.json").read_text())["epoch"] == 17
        assert len((src / "metrics_v18.jsonl").read_text().splitlines()) == 16                # input untouched
    finally:
        for p in (tmp_path / "input").rglob("*"):
            p.chmod(0o755)


# ── Review fixes (cavecrew 2026-12-21) ──────────────────────────────────────────────────────────────────────────
def test_shard_sampler_refuses_fewer_cases_than_ranks(brats_mod):
    with pytest.raises(ValueError):   # an empty shard would leave the other rank alone in the all-reduce
        brats_mod._ShardSampler(1, 4, 1, 2)


def test_resume_keeps_better_best_file_saved_before_a_kill(brats_mod, tmp_path, monkeypatch):
    """A kill between the best save and the resume checkpoint leaves the best file ahead of the checkpoint's
    best_score. The re-run epoch must not replace that better model with a worse one."""
    from test_bratsv18_v2 import _v1_run
    _v1_run(brats_mod, tmp_path, monkeypatch, epochs=1)
    best = torch.load(brats_mod.MODEL_SAVE_PATH, weights_only=False)
    best["combined_score"] = 0.9
    torch.save(best, brats_mod.MODEL_SAVE_PATH)
    ck = torch.load(brats_mod.LOCAL_CKPT_PATH, weights_only=False)
    ck["best_combined_score"] = 0.1
    torch.save(ck, brats_mod.LOCAL_CKPT_PATH)
    monkeypatch.setattr(brats_mod, "combined_score", lambda *a, **k: 0.5)
    _v1_run(brats_mod, tmp_path, monkeypatch, epochs=2)
    assert torch.load(brats_mod.MODEL_SAVE_PATH, weights_only=False)["combined_score"] == 0.9


def test_stage_resume_reads_past_a_torn_metrics_line(tmp_path):
    kt = _load_launcher()
    _fake_run(tmp_path / "in" / "a0-colab-ckpt", 16)
    newest = _fake_run(tmp_path / "in" / "a0-kaggle-s1" / "a0_cache_v2", 40)
    with open(newest / "metrics_v18.jsonl", "a") as f:
        f.write('{"epoch": 41, "seg_lo')          # SIGKILL mid-write
    assert Path(kt.stage_resume(tmp_path / "in", tmp_path / "out")) == newest


def test_probe_switches_train_infer_and_leave_a_trace(tmp_path, v2_cache):
    """F8 path on 2 ranks: plain b0 snapshot -> --init-from with S, L and P on -> infer writes presence probabilities."""
    base, out = tmp_path / "plain_run", tmp_path / "f8"
    args = [a for a in _argv(v2_cache, base, 2, 1, 1, "--recipe", "b0", "--snapshot-every", "1") if a != "--skip-alignment-check"]
    args[args.index("--num-workers") + 1] = "1"
    res, _ = _torchrun(tmp_path, _runner(tmp_path), *args, timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    snap = sorted((base / "snapshots").glob("*.pt"))[-1]
    hard = tmp_path / "hard.json"
    hard.write_text(json.dumps({"hard_cases": {v2_cache["train_ids"][0]: ["CC"]}}))
    args = [str(out) if a == str(base) else a for a in map(str, args)]
    res, _ = _torchrun(tmp_path, _runner(tmp_path), *args, "--init-from", str(snap), "--seed", "108", "--lr", "0.005", "--absent-dice",
                       "--presence-head", "--hard-cases", str(hard), "--patch-val-cases", "1", timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    log = (out / "train.log").read_text()
    assert f"[INIT] weights from {snap}" in log and "1 hard-negative cases drawn x3" in log and "LR=0.005" in log
    ck = torch.load(sorted((out / "snapshots").glob("*.pt"))[-1], weights_only=False)
    assert ck["flags"]["presence"] and ck["flags"]["absent_dice"] and ck["flags"]["seed"] == 108
    before = torch.load(snap, weights_only=False)["model"]
    assert "pres.weight" in ck["model"] and not torch.equal(before["enc.0.0.0.weight"], ck["model"]["enc.0.0.0.weight"])


def test_naming_loss_and_cc_bank_train_on_two_ranks(tmp_path, v2_cache):
    """Arm T of PROBE-PROTOCOL-2 on 2 ranks: both switches on, train donors only, named patch-val case, trace in the snapshot."""
    m = torch.zeros(4, 4, 4, dtype=torch.bool)
    m[1:, 1:, 1:] = True
    bank = [{"id": i, "mask": m, "contrast": torch.ones(4, 4, 4, 4).half()} for i in v2_cache["train_ids"][:2]]
    torch.save(bank, tmp_path / "bank.pt")
    out = tmp_path / "arm_t"
    args = [a for a in _argv(v2_cache, out, 2, 1, 1, "--recipe", "b0", "--snapshot-every", "1") if a != "--skip-alignment-check"]
    args[args.index("--num-workers") + 1] = "1"
    extra = ("--naming-loss", "--cc-bank", str(tmp_path / "bank.pt"), "--patch-val-ids", v2_cache["val_ids"][1])
    res, _ = _torchrun(tmp_path, _runner(tmp_path), *args, *extra, timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "2 cyst donors" in (out / "train.log").read_text()
    ck = torch.load(sorted((out / "snapshots").glob("*.pt"))[-1], weights_only=False)
    assert ck["flags"]["naming"] and ck["flags"]["cc_bank"]
    torch.save(bank + [{**bank[0], "id": v2_cache["val_ids"][0]}], tmp_path / "bank.pt")      # a val donor is refused
    args = [str(tmp_path / "leak") if a == str(out) else a for a in map(str, args)]
    res, _ = _torchrun(tmp_path, _runner(tmp_path), *args, *extra, timeout=300)
    assert res.returncode and "outside the train split" in res.stderr


def test_init_from_refuses_a_folder_that_would_resume(tmp_path, v2_cache):
    out = tmp_path / "run"
    out.mkdir()
    (out / "resume_checkpoint_v18.pt").write_bytes(b"x" * 2000)
    args = [*map(str, _argv(v2_cache, out, 1, 1, 1, "--recipe", "b0")), "--init-from", "ep095.pt"]
    res = subprocess.run([sys.executable, str(_runner(tmp_path)), *args], cwd=str(REPO_ROOT), env=_env(tmp_path),
                         capture_output=True, text=True, timeout=100)
    assert res.returncode and "--init-from" in res.stderr and "resume" in res.stderr
