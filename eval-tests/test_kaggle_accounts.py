"""scripts/kaggle/accounts.py against a fake `kaggle` program: no network, no real token."""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FAKE = '''#!/usr/bin/env python3
import json, os, sys
S = json.load(open(os.environ["FAKE_STATE"])); a = sys.argv[1:]
tok = os.environ.get("KAGGLE_API_TOKEN", "")
who = open(tok).read().strip() if os.path.exists(tok) else "alice"   # real CLI falls back to the default login
who = S["alias"].get(who, who)
print("Warning: outdated kaggle version")
if a[:2] == ["config", "view"]: print("- username: " + who)
elif a[0] == "quota": print(json.dumps([{"resource": "GPU", "remaining": S["quota"][who], "refreshAt": "2026-12-26"}]))
elif a[:2] == ["kernels", "status"]:
    if S.get("offline"): sys.exit("connection failed")
    if a[2] not in S["kernels"]: sys.exit("Cannot access kernel '%s' (Permission 'kernels.get' was denied)" % a[2])
    print('%s has status "KernelWorkerStatus.%s"' % (a[2], S["kernels"][a[2]]))
elif a[:2] == ["datasets", "status"]:
    if a[2] in S["hidden"].get(who, []): sys.exit("403")
    print("ready")
elif a[:2] == ["kernels", "push"]:
    json.dump([who, a], open(os.environ["FAKE_STATE"] + ".pushed", "w"))
'''


@pytest.fixture
def env(tmp_path):
    (tmp_path / "bin").mkdir()
    k = tmp_path / "bin/kaggle"; k.write_text(FAKE); k.chmod(0o755)
    for u in ("alice", "bob"):
        t = tmp_path / u; t.write_text(u); t.chmod(0o600)
    cfg = {"accounts": {u: {"username": u, "token_file": str(tmp_path / u)} for u in ("alice", "bob")},
           "runs": {"P0F1": "alice", "P0F2": "bob"}}
    state = {"alias": {}, "quota": {"alice": "30.00h", "bob": "30.00h"}, "kernels": {}, "hidden": {}}

    def go(*args, **kw):
        (tmp_path / "accounts.json").write_text(json.dumps({**cfg, **kw.pop("cfg", {})}))
        (tmp_path / "state").write_text(json.dumps({**state, **kw}))
        p = tmp_path / "state.pushed"; p.unlink(missing_ok=True)
        e = {**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "FAKE_STATE": str(tmp_path / "state"),
             "KAGGLE_ACCOUNTS": str(tmp_path / "accounts.json"), "UPLOAD_DIR": str(tmp_path / "up")}
        r = subprocess.run([sys.executable, str(ROOT / "scripts/kaggle/accounts.py"), *args], env=e, capture_output=True, text=True)
        return r, json.loads(p.read_text())[0] if p.exists() else None
    go.tmp = tmp_path
    return go


def test_launch_uses_assigned_account_and_shared_data(env):
    r, who = env("launch", "P0F2")
    assert r.returncode == 0, r.stderr
    assert who == "bob"
    m = json.loads((env.tmp / "up/probes3-p0f2-kernel/kernel-metadata.json").read_text())
    assert m["id"] == "bob/probes3-p0f2" and m["is_private"] is True
    assert m["dataset_sources"] == ["lbhargav0914/probes3-pkg", "lbhargav0914/brats-cache-v2-a0"]


@pytest.mark.parametrize("run,state,msg", [
    ("P0F3", {}, "no account"),
    ("P0F2", {"alias": {"bob": "alice"}}, "logs in as"),
    ("P0F2", {"quota": {"alice": "30.00h", "bob": "4.02h"}}, "4.02"),
    ("P0F2", {"kernels": {"alice/probes3-p0f2": "RUNNING"}}, "already"),
    ("P0F2", {"offline": True}, "connection failed"),
    ("P0F2", {"hidden": {"bob": ["lbhargav0914/probes3-pkg"]}}, "cannot read"),
])
def test_launch_refuses(env, run, state, msg):
    r, who = env("launch", run, **state)
    assert r.returncode != 0 and msg in r.stderr and who is None


def test_two_fold_kernel_launches_and_never_runs_a_fold_twice(env):
    plan = {"cfg": {"runs": {"P0F1": "alice", "P0F2": "bob", "P0F12": "alice"}}}
    r, who = env("launch", "P0F12", **plan)
    assert r.returncode == 0, r.stderr
    assert who == "alice" and json.loads((env.tmp / "up/probes3-p0f12-kernel/kernel-metadata.json").read_text())["id"] == "alice/probes3-p0f12"
    for run, kernel in (("P0F12", "bob/probes3-p0f2"), ("P0F1", "alice/probes3-p0f12")):
        r, who = env("launch", run, kernels={kernel: "RUNNING"}, **plan)
        assert r.returncode != 0 and "already" in r.stderr and who is None, run
    r, who = env("launch", "P0F12", quota={"alice": "9.00h", "bob": "30.00h"}, **plan)   # 5 h per fold
    assert r.returncode != 0 and "9.00h" in r.stderr and who is None


def test_dead_token_or_open_permissions_never_push(env):
    (env.tmp / "bob").chmod(0o644)
    r, who = env("launch", "P0F2")
    assert r.returncode != 0 and "chmod 600" in r.stderr and who is None
    (env.tmp / "bob").unlink()
    r, who = env("launch", "P0F2")
    assert r.returncode != 0 and who is None


def test_status_and_exec(env):
    r, _ = env("status", kernels={"alice/probes3-p0f1": "COMPLETE"})
    assert r.returncode == 0 and "COMPLETE" in r.stdout and "not launched" in r.stdout and "30.00h" in r.stdout
    r, _ = env("exec", "bob", "config", "view")
    assert "username: bob" in r.stdout
