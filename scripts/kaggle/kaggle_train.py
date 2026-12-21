"""Kaggle 2xT4 launcher for one run (RUN; now B0, D-014). Kernel code file: `kaggle kernels push -p scripts/kaggle`.

1. Finds the cache v2 base .pt files and the newest run folder of the same config under /kaggle/input (read-only).
2. Copies that run folder into /kaggle/working/<RUN>, where the trainer auto-resumes from it.
3. Clones the repo and runs `torchrun -m src.train --config configs/<RUN>_kaggle.yaml` under a wall-clock budget,
   so the kernel ends normally and Kaggle saves /kaggle/working (the next session's input).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
RUN = "b0"
INPUT, OUT = "/kaggle/input", f"/kaggle/working/{RUN}"
REPO_URL, BRANCH, CONFIG = "https://github.com/Bhargav021/BraTs-Challenge-6.git", "cache-v2", f"configs/{RUN}_kaggle.yaml"
# Kaggle kills a session at 12 h with SIGKILL and may then skip saving the output. Stop well before.
BUDGET_H = 10.5
STATE = ("resume_checkpoint_v18.pt", "best_brats_v18.pt", "metrics_v18.jsonl", "run_config.json", "train.log")


def _last_epoch(run_dir):
    """Last epoch in metrics_v18.jsonl, skipping a torn last line (a SIGKILL mid-write)."""
    try:
        with open(os.path.join(run_dir, "metrics_v18.jsonl")) as f:
            lines = f.read().splitlines()
    except OSError:
        return 0
    for line in reversed(lines):
        try:
            return json.loads(line)["epoch"]
        except (ValueError, KeyError):
            continue
    return 0


def _run_config_name(run_dir):
    try:
        with open(os.path.join(run_dir, "run_config.json")) as f:
            return os.path.basename(json.load(f)["args"]["config"] or "")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def stage_resume(root, out, config=None):
    """Copy the newest run folder under root (highest last metrics epoch) into out; with config, only runs started
    from that config file (another arm's checkpoint would be refused by the trainer's recipe/input guard anyway).

    Returns the source folder, or None when out already holds a run (never clobber it) or root has no run state.
    """
    if os.path.exists(os.path.join(out, "resume_checkpoint_v18.pt")):
        return None
    os.makedirs(out, exist_ok=True)
    runs = [os.path.dirname(p) for p in glob.glob(os.path.join(str(root), "**", "resume_checkpoint_v18.pt"), recursive=True)]
    if config:
        runs = [r for r in runs if _run_config_name(r) == os.path.basename(config)]
    if not runs:
        return None
    src = max(runs, key=_last_epoch)
    names = STATE + tuple(os.path.basename(p) for p in glob.glob(os.path.join(src, "splits*.json")))
    for name in names:
        if os.path.exists(os.path.join(src, name)):
            shutil.copyfile(os.path.join(src, name), os.path.join(out, name))   # copyfile drops read-only mode bits
        else:
            print(f"[stage] WARNING: {name} missing in {src}", flush=True)
    print(f"[stage] resume state from {src} (last epoch {_last_epoch(src)}) -> {out}", flush=True)
    return src


def find_cache_dir(root):
    """Folder with the most cache v2 base .pt files (Kaggle mounts private datasets at varying depths)."""
    hits = [os.path.dirname(h) for h in glob.glob(os.path.join(str(root), "**", "BraTS-PED-*-000.pt"), recursive=True)]
    if not hits:
        sys.exit(f"ERROR: no BraTS-PED-*.pt under {root}: attach the brats-cache-v2-a0 dataset")
    return max(sorted(set(hits)), key=hits.count)


def _sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True)


def main():
    _sh("nvidia-smi -L; free -g; df -h /dev/shm /kaggle/working; nproc")
    import numpy, torch
    print(f"[env] torch {torch.__version__}, numpy {numpy.__version__}", flush=True)
    if int(numpy.__version__.split(".")[0]) < 2:   # the cache .pt files pickle numpy 2 arrays (numpy._core)
        sys.exit("ERROR: numpy < 2 cannot load the cache v2 files: switch the kernel environment to the latest image")
    cache = find_cache_dir(INPUT)
    print(f"[stage] cache: {cache} ({len(glob.glob(os.path.join(cache, '*.pt')))} files)", flush=True)
    if stage_resume(INPUT, OUT, CONFIG) is None and not os.path.exists(os.path.join(OUT, "resume_checkpoint_v18.pt")):
        print(f"[stage] NO {RUN} resume state under {INPUT}: FRESH START at epoch 1 (attach the last session's "
              f"output to continue)", flush=True)
    repo = "/tmp/brats"   # outside /kaggle/working: not part of the saved output
    subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, repo], check=True)
    _sh(f"git -C {repo} log -1 --format='code: %h %s'")
    if not os.path.exists(os.path.join(repo, CONFIG)):
        sys.exit(f"ERROR: {CONFIG} not on GitHub {BRANCH}: commit and push the Kaggle code, then push the kernel again")

    ngpu = torch.cuda.device_count()
    if ngpu == 0:
        sys.exit("ERROR: no GPU: set the kernel accelerator to GPU T4 x2")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ngpu}",
           "-m", "src.train", "--config", CONFIG, "--data-dir", cache]
    if ngpu == 1:   # the config assumes 2 GPUs: double the accumulation to keep the effective batch
        import yaml
        with open(os.path.join(repo, CONFIG)) as f:
            cmd += ["--accum-steps", str(2 * yaml.safe_load(f)["accum_steps"])]
    secs = int(BUDGET_H * 3600 - (time.time() - T0))
    if secs < 1800:   # `timeout 0` would mean no limit at all
        sys.exit(f"ERROR: only {secs} s of the {BUDGET_H} h budget left after setup")
    env = {**os.environ, "NCCL_P2P_DISABLE": "1", "PYTHONUNBUFFERED": "1"}   # P2P: common 2xT4 NCCL hang fix
    print(f"[launch] {ngpu} GPU(s), budget {secs / 3600:.2f} h: {' '.join(cmd)}", flush=True)
    with open(os.path.join(OUT, "console.log"), "a") as log:
        p = subprocess.Popen(["timeout", "--signal=TERM", "--kill-after=120", str(secs), *cmd], cwd=repo, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        rc = p.wait()
    msg = {0: "finished", 124: f"stopped at the {BUDGET_H} h budget: version the run folder and push again to resume"}
    print(f"[launch] training {msg.get(rc, f'FAILED rc={rc}: read train.log and status_v18.json')}", flush=True)
    # Exit 0 even on failure: the run folder is what the next session resumes from, so it must be saved.


if __name__ == "__main__":
    main()
