#!/usr/bin/env python3
"""Kaggle accounts and which account runs which probe. Config: ~/.kaggle/accounts.json (outside the repo).

  accounts.py status                 login and GPU quota of each account, state of each planned run
  accounts.py launch P0F1            check, then push that run on its assigned account
  accounts.py exec main kernels output lbhargav0914/probes3-p0f1 -p DIR    any kaggle command as that account

Config: {"accounts": {"main": {"username": "...", "token_file": "~/.kaggle/access_token"}}, "runs": {"P0F1": "main"}}
One account = one person (Kaggle rule). The run plan is written by hand; nothing moves to another account
when quota runs out. Datasets stay with their one owner, who shares them with the other usernames on Kaggle.
"""
import json
import os
import re
import subprocess
import sys

CONFIG = os.path.expanduser(os.environ.get("KAGGLE_ACCOUNTS", "~/.kaggle/accounts.json"))
PUSH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "push_probes3.sh")
DATA_OWNER = "lbhargav0914"
HOURS = 5.0   # GPU hours per fold that must be left before a launch (one fold is about 4.3 h, estimate; P0F0 took 3.8 h)


def folds(run: str) -> set:
    """Single runs a kernel holds: P0F12 -> {P0F1, P0F2}; any other name stands for itself."""
    m = re.fullmatch(r"(P0|E|H)F([0-4]+)", run)
    if m and len(set(m[2])) < len(m[2]):
        sys.exit(f"{run} names a fold twice")
    return {f"{m[1]}F{k}" for k in m[2]} if m else {run}


def env_of(cfg, name):
    if name not in cfg["accounts"]:
        sys.exit(f"unknown account {name!r}; known: {', '.join(cfg['accounts'])}")
    a = cfg["accounts"][name]
    tok = os.path.expanduser(a["token_file"])
    if not os.path.isfile(tok):
        sys.exit(f"{name}: token file {tok} is missing")
    if os.stat(tok).st_mode & 0o077:
        sys.exit(f"{name}: other users can read {tok}; run: chmod 600 {tok}")
    return {**os.environ, "KAGGLE_API_TOKEN": tok, "KERNEL_OWNER": a["username"]}


def kaggle(env, *args):
    r = subprocess.run(["kaggle", *args], env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def login(cfg, name):
    """Environment of that account. The CLI silently uses the default login when a token is dead, so check the name."""
    env = env_of(cfg, name)
    out = kaggle(env, "config", "view")[1]
    m = re.search(r"username: (\S+)", out)
    want, got = env["KERNEL_OWNER"], m and m[1]
    if got != want:
        sys.exit(f"{name}: token logs in as {got}, config says {want}")
    return env


def quota(env):
    rc, out = kaggle(env, "quota", "--format", "json")
    m = re.search(r"^\[.*^\]|^\[.*\]$", out, re.S | re.M)
    if rc or not m:
        sys.exit(f"quota check failed: {out.strip()[-300:]}")
    return next(q for q in json.loads(m[0]) if q["resource"] == "GPU")


def state(env, run):
    rc, out = kaggle(env, "kernels", "status", f"{env['KERNEL_OWNER']}/probes3-{run.lower()}")
    m = re.search(r"KernelWorkerStatus\.(\w+)", out)
    if m:
        return m[1]
    if "Permission 'kernels.get' was denied" in out:   # Kaggle's answer for a kernel that does not exist
        return None
    sys.exit(f"{run}: status check failed: {out.strip()[-300:]}")


def launch(cfg, run):
    if run not in cfg["runs"]:
        sys.exit(f"{run} has no account under \"runs\" in {CONFIG}")
    envs = {n: login(cfg, n) for n in cfg["accounts"]}
    for r in (r for r in cfg["runs"] if folds(r) & folds(run)):   # every planned kernel that holds one of these folds
        for n, e in envs.items():
            if s := state(e, r):
                sys.exit(f"{r} already exists on {n} ({s}); pushing {run} would run a fold twice")
    name = cfg["runs"][run]
    if name not in envs:
        sys.exit(f"{run} is assigned to unknown account {name!r}")
    env, q, need = envs[name], quota(envs[name]), HOURS * len(folds(run))
    if float(q["remaining"].rstrip("h")) < need:
        sys.exit(f"{name}: {q['remaining']} GPU left, {need} h needed; refresh {q['refreshAt']}")
    for d in ["halfdata-pkg" if run.startswith("HF") else "probes3-pkg", "brats-cache-v2-a0"] + ["resencl-openmind-mae"] * run.startswith("E"):
        if kaggle(env, "datasets", "status", f"{DATA_OWNER}/{d}")[0]:
            sys.exit(f"{name} cannot read {DATA_OWNER}/{d}; its owner must share it with {env['KERNEL_OWNER']}")
    print(f"{run} on {name} ({env['KERNEL_OWNER']}), {q['remaining']} GPU left", flush=True)
    sys.exit(subprocess.run(["bash", PUSH, run], env=env).returncode)


def status(cfg):
    envs = {n: login(cfg, n) for n in cfg["accounts"]}
    for n, e in envs.items():
        q = quota(e)
        print(f"{n} ({e['KERNEL_OWNER']}): GPU left {q['remaining']}, refresh {q['refreshAt']}")
    for run, n in cfg["runs"].items():
        print(f"{run} on {n}: {state(envs[n], run) or 'not launched'}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not os.path.isfile(CONFIG):
        sys.exit(f"{CONFIG} is missing. {__doc__}")
    cfg = json.load(open(CONFIG))
    if a == ["status"]:
        status(cfg)
    elif len(a) == 2 and a[0] == "launch":
        launch(cfg, a[1])
    elif len(a) > 2 and a[0] == "exec":
        sys.exit(subprocess.run(["kaggle", *a[2:]], env=login(cfg, a[1])).returncode)
    else:
        sys.exit(__doc__)
