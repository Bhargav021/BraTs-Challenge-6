"""Kaggle 2xT4 kernels for the probes of docs/PROBE-PROTOCOL.md. KIND is set by scripts/kaggle/push_probes.sh.

smoke  every GPU path once, a few steps and cases     A, B  the two factorial blocks (train, then val inference)
smoke2, 2A, 2B  the same for docs/PROBE-PROTOCOL-2.md (R1-R6), with the naming readout after each run
G      B0 ep095: G1/G2 features, G3 ablations, G4 TTA, then G5 memorisation
Inputs: probes-pkg (pkg.tgz: code, configs, ep095 pred_raw), b0-snapshots-50-100 (ep095.pt), brats-cache-v2-a0.
Scoring is CPU work and runs locally on the downloaded npz files.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

KIND = "smoke"
T0 = time.time()
IN, WORK, PKG = "/kaggle/input", "/kaggle/working", "/tmp/pkg"
BLOCKS = {"smoke": ("F8",), "A": ("F1", "F4", "F6", "F7"), "B": ("F2", "F3", "F5", "F8"), "G": (),
          "smoke2": ("R3",), "2A": ("R1", "R2", "R3"), "2B": ("R4", "R5", "R6")}
SMOKE, py = KIND.startswith("smoke"), sys.executable
env = {**os.environ, "PYTHONPATH": f"{PKG}:{PKG}/Evals", "PYTHONUNBUFFERED": "1", "NCCL_P2P_DISABLE": "1"}


def one(pattern):
    hits = glob.glob(f"{IN}/**/{pattern}", recursive=True)
    if not hits:
        sys.exit(f"ERROR: {pattern} not found under {IN}: dataset not attached")
    return hits[0]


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


os.makedirs(PKG, exist_ok=True)
subprocess.run(["tar", "xzf", one("pkg.tgz"), "-C", PKG], check=True)
CK = one("ep095.pt")
hits = [os.path.dirname(h) for h in glob.glob(f"{IN}/**/BraTS-PED-*-000.pt", recursive=True)]
DATA = max(sorted(set(hits)), key=hits.count) if hits else sys.exit("ERROR: attach brats-cache-v2-a0")
INIT_SHA = hashlib.sha256(open(CK, "rb").read()).hexdigest()
sh("nvidia-smi -L; nproc; free -g | head -2")
import torch  # noqa: E402
if torch.cuda.device_count() != 2:
    sys.exit(f"ERROR: need 2 GPUs (batch 2 over DDP), got {torch.cuda.device_count()}")


def train(run, extra=""):
    cfg = f"configs/probes/{run}.yaml"
    sh(f"{py} -m torch.distributed.run --standalone --nproc_per_node=2 -m src.train --config {cfg} --data-dir {DATA} {extra}",
       log=f"{WORK}/{run}.console.log")
    sh(f"grep -E 'EPOCH-SUMMARY|INIT|hard-negative' {WORK}/{run}/train.log | cut -c1-330 || true")
    sh(f"rm -f {WORK}/{run}/resume_checkpoint_v18.pt {WORK}/{run}/best_brats_v18.pt")   # the last snapshot is the result


def infer(ck, out, extra=""):
    return (f"{py} -m src.infer --ckpt {ck} --splits configs/splits.json --data-dir {DATA} --out-dir {out} --device cuda {extra}")


def run_json(run, n_epochs):
    d = f"{WORK}/{run}"
    rc, st, meta = (json.load(open(f"{d}/{f}")) for f in ("run_config.json", "status_v18.json", "preds/meta.json"))
    rows = [json.loads(x) for x in open(f"{d}/metrics_v18.jsonl")]
    a = rc["args"]
    json.dump({"run": run, "flags": [int(bool(a["hard_cases"])), int(a["absent_dice"]), int(a["presence_head"])], "seed": a["seed"],
               "naming": bool(a["naming_loss"]), "cc_bank": bool(a["cc_bank"]),
               "lr": a["lr"], "status": st["status"], "epochs": len(rows), "updates": sum(r["n_updates"] for r in rows),
               "nonfinite": sum(r["n_nonfinite_skipped"] + r["n_grad_skipped"] for r in rows),
               "load_errors": sum("[load err]" in x or "[getitem err]" in x for x in open(f"{WORK}/{run}.console.log", errors="replace")), "script_sha256": rc["script_sha256"], "init_sha256": INIT_SHA,
               "n_ok": meta["n_ok"], "n_total": meta["n_total"], "train_loss": [r["seg_loss"] for r in rows],
               "minutes": round((time.time() - T0) / 60, 1)}, open(f"{d}/run.json", "w"), indent=1)
    print(open(f"{d}/run.json").read(), flush=True)


for run in BLOCKS[KIND]:
    ep = 1 if SMOKE else 12
    train(run, f"--init-from {CK}" + (" --epochs 1 --snapshot-every 1 --patches-per-scan-train 1" if SMOKE else ""))
    snap, jobs = f"{WORK}/{run}/snapshots/ep{ep:03d}.pt", []
    jobs.append(sh(infer(snap, f"{WORK}/{run}/preds", "--limit 2" if SMOKE else ""), log=f"{WORK}/{run}.infer.log", gpu=0, check=False))
    if run[0] == "R":   # naming readout on the other GPU
        jobs.append(sh(" && ".join(f"{py} -m src.probe_features --ckpt {snap} --splits configs/splits.json --data-dir {DATA} --split {s} "
                                   f"--preds {PKG}/ep095_preds/{s} --out-dir {WORK}/{run}/features/{s} --limit {n}"
                                   for s, n in (("val", 2 if SMOKE else 39), ("train", 2 if SMOKE else 60))), log=f"{WORK}/{run}.features.log", gpu=1, check=False))
    if any([j.wait() for j in jobs]):
        sh(f"tail -n 40 {WORK}/{run}.*.log")
        sys.exit(f"ERROR: inference or readout of {run} failed")
    run_json(run, ep)

if KIND in ("smoke", "G"):
    lim = " --limit 2" if SMOKE else ""
    feat = [f"{py} -m src.probe_features --ckpt {CK} --splits configs/splits.json --data-dir {DATA} --split {s} "
            f"--preds {PKG}/ep095_preds/{s} --out-dir {WORK}/G1/{s}{lim}" for s in ("train", "val")]
    abl = [infer(CK, f"{WORK}/G3/{m}/preds", f"--ablate {m}{lim}") for m in
           (("t2f", "ctx8") if SMOKE else ("t1c", "t1n", "t2f", "t2w", "ctx0", "ctx8", "ctx32"))]
    jobs = [sh(" && ".join(c), log=f"{WORK}/G_gpu{g}.log", gpu=g, check=False)
            for g, c in enumerate((feat + [infer(CK, f"{WORK}/G4/preds", "--tta" + lim)], abl))]
    rcs = [j.wait() for j in jobs]
    sh(f"tail -n 5 {WORK}/G_gpu*.log")
    if any(rcs):
        sys.exit(f"ERROR: inference chains failed {rcs}: read G_gpu*.log")
    train("G5", "--epochs 1 --snapshot-every 1 --patches-per-scan-train 10" if SMOKE else "")
    ep = 1 if SMOKE else 10
    sh(infer(f"{WORK}/G5/snapshots/ep{ep:03d}.pt", f"{WORK}/G5/preds").replace("configs/splits.json", "configs/probes/splits_g5_score.json"),
       log=f"{WORK}/G5.infer.log", gpu=0)
    if json.load(open(f"{WORK}/G5/preds/meta.json"))["n_ok"] != 8:
        sys.exit("ERROR: G5 inference incomplete")
sh(f"du -sh {WORK}")
print(f"PROBES_DONE kind={KIND} minutes={(time.time() - T0) / 60:.1f}", flush=True)
