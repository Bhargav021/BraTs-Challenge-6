"""Kaggle 2xT4 kernel for docs/PROBE-PROTOCOL-3.md. KIND is set by scripts/kaggle/push_probes3.sh.

P0F0..P0F4, EF0..EF4   one run: train on the fold, then predict its val cases (both GPUs) with softmax maps
HF0..HF4               half the training patients (experiments/half_data/CARD.md); HF01 = two folds in one kernel
P0F12, P0F34 ...       two P0 runs, one after the other, in one kernel (each as above; output in /kaggle/working/<run>)
smoke3                 P0F0 and EF0 with 48 train cases, 1 patch per scan, 2 predicted cases and 6 epochs, so that E passes all
                       three phases of its schedule (decoder only, whole network rising, poly)
Inputs: probes3-pkg (pkg.tgz: code, configs), brats-cache-v2-a0, and for E resencl-openmind-mae (checkpoint_final.pth).
Output per run in /kaggle/working/<run>: preds/, maps/, run.json, snapshots/, logs. The resume checkpoint is deleted only
after a complete run, so it stays in the output of a failed one (a repeat starts from scratch, protocol section 4).
Elsewhere (Colab, one T4): set PROBES3_IN (a folder holding pkg.tgz, the case files and checkpoint_final.pth) and PROBES3_WORK.
One GPU trains 2 patches per step instead of 2 GPUs x 1, so the batch stays 2 (414 instead of 416 updates per epoch).
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

KIND = "smoke3"
T0 = time.time()
IN, WORK, PKG = os.environ.get("PROBES3_IN", "/kaggle/input"), os.environ.get("PROBES3_WORK", "/kaggle/working"), "/tmp/pkg"
BUDGET_MIN = int(os.environ.get("PROBES3_BUDGET_MIN", 630))   # training minutes from the kernel start: Kaggle stops a session at 12 h
SMOKE, EPOCHS, py = KIND.startswith("smoke"), 6 if KIND.startswith("smoke") else 72, sys.executable
ENC_SHA = "7a847af785635335c00e711d16ff4d225d86ecd5992b14c059df2b520e3ee933"
P0_CODE_SHA = "e3ee4ef0b5cb8965e7444bf229b93f3ce588605bc48e5cec0f810f342d6bbb03"   # H is compared with the finished P0 runs, so its code must be theirs
NEED_GB = 6   # estimate for E: resume 0.8 + its temporary copy 0.8 + best 0.4 + last snapshot 0.4 + maps < 0.1 = 2.5; P0 about 0.8
env = {**os.environ, "PYTHONPATH": f"{PKG}:{PKG}/Evals", "PYTHONUNBUFFERED": "1", "NCCL_P2P_DISABLE": "1"}


def runs_of(kind):
    """smoke3, one run (P0F1), or two P0 folds one after the other (P0F12: about 7.5 h of the 12 h session)."""
    if kind == "smoke3":
        return ("P0F0", "EF0")
    arm, folds = kind.split("F")
    if len(set(folds)) < len(folds):
        sys.exit(f"ERROR: {kind} names a fold twice")
    return tuple(f"{arm}F{k}" for k in folds)


def cfg_dir(run):
    return "configs/half_data" if run[0] == "H" else "configs/probes3"


def split_of(run):
    return f"configs/{'half_data' if run[0] == 'H' else 'cv5'}/fold{run[-1]}.json"


def train_cmd(run: str, data: str, enc: "str | None", ngpu: int, elapsed_min: int) -> str:
    """torchrun command of one run, cut off BUDGET_MIN minutes after the kernel start (a hanging run must not eat the session).
    Batch 2 per step either way: 2 GPUs x 1 patch (the config), or 1 GPU x 2 patches."""
    return (f"timeout -k 60 {max(1, BUDGET_MIN - elapsed_min)}m {py} -m torch.distributed.run --standalone --nproc_per_node={ngpu} -m src.train "
            f"--config {cfg_dir(run)}/{run}.yaml --data-dir {data} --output-dir {WORK}/{run}" + (" --batch-size 2" if ngpu == 1 else "")
            + (f" --encoder-init {enc}" if run[0] == "E" else "")
            + (f" --epochs {EPOCHS} --snapshot-every {EPOCHS} --patches-per-scan-train 1 --splits-file /tmp/smoke_split.json" if SMOKE else ""))


def one(pattern):
    hits = glob.glob(f"{IN}/**/{pattern}", recursive=True)
    if not hits:
        sys.exit(f"ERROR: {pattern} not found under {IN}: dataset not attached")
    return hits[0]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def code_sha():
    """One hash over all code that makes the predictions: trainer, networks, data, inference."""
    files = ["codebase/Bratsv18.py", "Evals/src/infer.py"] + sorted(glob.glob("src/**/*.py", root_dir=PKG, recursive=True))
    return hashlib.sha256("".join(f"{f} {sha(os.path.join(PKG, f))}\n" for f in files).encode()).hexdigest()


def sh(cmd, log=None, gpu=None, check=True):
    print(f"+ [{(time.time() - T0) / 60:.1f} min] {cmd}", flush=True)
    e = env if gpu is None else {**env, "CUDA_VISIBLE_DEVICES": str(gpu)}
    p = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], cwd=PKG, env=e, stdout=open(log, "a") if log else None,
                         stderr=subprocess.STDOUT if log else None)
    if not check:
        return p
    if p.wait():
        if log:
            subprocess.run(["tail", "-n", "60", log])
        sys.exit(f"ERROR rc={p.returncode}: {cmd}")


def check_split(split, data, n=259):
    s = json.load(open(split))
    ids = [i.removesuffix(".pt") for i in s["train_ids"] + s["val_ids"]]
    if len(ids) != n or len(set(ids)) != n:
        sys.exit(f"ERROR: {split}: {len(ids)} ids, {len(set(ids))} unique, expected {n}")
    bad = [i for i in ids if not os.path.isfile(f"{data}/{i}.pt") or not os.path.getsize(f"{data}/{i}.pt")]
    if bad:
        sys.exit(f"ERROR: {len(bad)} case files of {split} missing or empty in {data}: {bad[:5]}")


def check_config(run, data):
    """Parse with the real parser (this also imports the trainer and infer.py), then compare with protocol section 4."""
    r = subprocess.run([py, "-c", "import json, sys; from src import infer as I; print(json.dumps(vars(I.B.parse_args(sys.argv[1:]))))",
                        "--config", f"{cfg_dir(run)}/{run}.yaml"], cwd=PKG, env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"ERROR: config of {run} does not parse:\n{r.stderr[-3000:]}")
    a, fold = json.loads(r.stdout.splitlines()[-1]), int(run[-1])
    # output_dir is the frozen config's value; train_cmd passes --output-dir WORK/run
    want = {"arch": "resencl" if run[0] == "E" else "plain", "seed": 301 + fold, "lr": 1e-3 if run[0] == "E" else 1e-2, "epochs": 72, "splits_file": split_of(run),
            "output_dir": f"/kaggle/working/{run}", "recipe": "b0", "cache": "v2", "init_from": None, "batch_size": 1, "accum_steps": 1,
            "patches_per_scan_train": 8 if run[0] == "H" else 4, "snapshot_every": 72, "naming_loss": False, "cc_bank": None, "absent_dice": False,
            "presence_head": False, "no_aug": False, "hard_cases": None}
    if bad := {k: (a[k], v) for k, v in want.items() if a[k] != v}:
        sys.exit(f"ERROR: config of {run}, (found, expected): {bad}")
    if run[0] != "H":
        return check_split(f"{PKG}/{a['splits_file']}", data)
    h, full = (json.load(open(f"{PKG}/{f}")) for f in (a["splits_file"], f"configs/cv5/fold{fold}.json"))
    if h["val_ids"] != full["val_ids"] or len(h["train_ids"]) != 104 or not set(h["train_ids"]) <= set(full["train_ids"]):
        sys.exit(f"ERROR: {run}: not 104 of P0's training patients with P0's val patients")
    if (got := code_sha()) != P0_CODE_SHA:
        sys.exit(f"ERROR: {run}: code hash {got} is not P0's {P0_CODE_SHA}")
    check_split(f"{PKG}/{a['splits_file']}", data, 104 + len(full["val_ids"]))


def merge_meta(out, n):
    ms = [json.load(open(f)) for f in sorted(glob.glob(f"{out}/meta_shard*.json"))]
    if len(ms) != n:
        sys.exit(f"ERROR: {len(ms)} inference shards in {out}, expected {n}")
    m = {**ms[0], **{k: sum((x[k] for x in ms[1:]), ms[0][k]) for k in ("n_total", "n_ok", "unlabeled", "failed")}}
    m["sec_per_case"] = max(x["sec_per_case"] or 0 for x in ms)
    json.dump(m, open(f"{out}/meta.json", "w"), indent=1)
    return m


def run_json(run, encoder_sha, t0=T0):
    d = f"{WORK}/{run}"
    rc, st, meta = (json.load(open(f"{d}/{f}")) for f in ("run_config.json", "status_v18.json", "preds/meta.json"))
    rows, a = [json.loads(x) for x in open(f"{d}/metrics_v18.jsonl")], rc["args"]
    r = {"run": run, "arch": a["arch"], "seed": a["seed"], "lr": a["lr"], "naming": bool(a["naming_loss"]), "cc_bank": bool(a["cc_bank"]),
         "status": st["status"], "epochs": len(rows), "updates": sum(x["n_updates"] for x in rows),
         "nonfinite": sum(x["n_nonfinite_skipped"] + x["n_grad_skipped"] for x in rows),
         "load_errors": sum("[load err]" in x or "[getitem err]" in x for x in open(f"{WORK}/{run}.console.log", errors="replace")),
         "script_sha256": rc["script_sha256"], "code_sha256": code_sha(), "encoder_sha256": encoder_sha, "splits_sha256": sha(os.path.join(PKG, a['splits_file'])),
         "n_ok": meta["n_ok"], "n_total": meta["n_total"], "train_loss": [x["seg_loss"] for x in rows],
         "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(r, open(f"{d}/run.json", "w"), indent=1)
    print(json.dumps(r), flush=True)
    return r


def main():
    os.makedirs(PKG, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    subprocess.run(["tar", "xzf", one("pkg.tgz"), "-C", PKG], check=True)
    one("BraTS-PED-*-000.pt")
    dirs = {os.path.dirname(f) for f in glob.glob(f"{IN}/**/BraTS-PED-*-000.pt", recursive=True)}
    if len(dirs) != 1:
        sys.exit(f"ERROR: case files in more than one folder: {sorted(dirs)}")
    data = dirs.pop()
    free = shutil.disk_usage(WORK).free / 1e9
    if free < NEED_GB:
        sys.exit(f"ERROR: {free:.1f} GB free in {WORK}, need {NEED_GB}")
    sh("nvidia-smi -L; nproc; free -g | head -2")
    import torch
    if (ngpu := torch.cuda.device_count()) not in (1, 2):
        sys.exit(f"ERROR: need 1 or 2 GPUs (batch 2: 2 GPUs x 1 patch or 1 GPU x 2 patches), got {ngpu}")
    runs, enc = runs_of(KIND), None
    for run in runs:
        check_config(run, data)
    if any(r[0] == "E" for r in runs):
        enc = one("checkpoint_final.pth")
        if (got := sha(enc)) != ENC_SHA:
            sys.exit(f"ERROR: {enc} has sha256 {got}, expected {ENC_SHA}")
    print(f"CHECKS_OK {(time.time() - T0):.0f} s, {free:.1f} GB free, data {data}", flush=True)

    for run in runs:
        t_run = time.time()
        d, e, split = f"{WORK}/{run}", run[0] == "E", split_of(run)
        n_val = json.load(open(f"{PKG}/{split}"))["n_val"]
        if SMOKE:
            s = json.load(open(f"{PKG}/{split}"))
            json.dump({**s, "train_ids": s["train_ids"][:48], "n_train": 48}, open("/tmp/smoke_split.json", "w"))
            n_val = 2
        sh(train_cmd(run, data, enc, ngpu, int((time.time() - T0) / 60)), log=f"{d}.console.log")
        sh(f"grep -E 'EPOCH-SUMMARY|INIT|\\[E\\]' {d}/train.log | cut -c1-330 || true")
        jobs = [sh(f"timeout -k 60 {180 // ngpu}m {py} -m src.infer --ckpt {d}/snapshots/ep{EPOCHS:03d}.pt --splits {split} --data-dir {data} "
                   f"--out-dir {d}/preds --device cuda --save-maps --shard {g}/{ngpu}" + (" --limit 2" if SMOKE else ""),
                   log=f"{d}.infer{g}.log", gpu=g, check=False) for g in range(ngpu)]
        if any([j.wait() for j in jobs]):
            sh(f"tail -n 40 {d}.infer*.log")
            sys.exit(f"ERROR: inference of {run} failed")
        merge_meta(f"{d}/preds", ngpu)
        r = run_json(run, ENC_SHA if e else None, t_run)
        if r["status"] != "completed" or r["epochs"] != EPOCHS or not r["n_ok"] == r["n_total"] == n_val or r["load_errors"]:
            sh(f"tail -n 40 {d}.console.log {d}.infer*.log")
            sys.exit(f"ERROR: {run} is incomplete, see run.json; checkpoints kept")
    for run in runs:
        sh(f"rm -f {WORK}/{run}/resume_checkpoint_v18.pt {WORK}/{run}/best_brats_v18.pt")   # the last snapshot is the result
    sh(f"du -sh {WORK}")
    print(f"PROBES_DONE kind={KIND} minutes={(time.time() - T0) / 60:.1f}", flush=True)


if __name__ == "__main__":
    main()
