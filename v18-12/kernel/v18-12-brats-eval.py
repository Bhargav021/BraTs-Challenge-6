import glob, os, subprocess, sys


def sh(c, env=None):
    print("+", c, flush=True)
    subprocess.run(["bash", "-o", "pipefail", "-c", c], check=True, env=env)


IN = "/kaggle/input"
WORK = "/kaggle/working"

# 1. Inspect mounted datasets and verify 2x T4 GPUs
sh(f"nvidia-smi -L; find {IN} -maxdepth 4 | head -60 || true")  # head may SIGPIPE find under pipefail


def find_one(pattern, what):
    hits = sorted(glob.glob(f"{IN}/**/{pattern}", recursive=True))
    if not hits:
        sys.exit(f"ERROR: could not find {what} ({pattern}) under {IN}")
    print(f"{what}: {hits[0]}", flush=True)
    return hits[0]


# 2. Unpack v18-12 eval package and locate runner + scan .pt files
tgz = glob.glob(f"{IN}/**/*evalpkg.tgz", recursive=True)
REPO = f"{WORK}/repo"
sh(f"mkdir -p {REPO}")
if tgz:
    sh(f"tar xzf {tgz[0]} -C {REPO}")
else:
    infer = find_one("src/infer.py", "unpacked package")
    sh(f"cp -r {os.path.dirname(os.path.dirname(infer))}/. {REPO}/")
runner = find_one("run_eval.sh", "runner")

# Only the training-layout val cache may be mounted (brats-dataset is a different layout).
first_pt = find_one("brats-ped-val-trainlayout/**/BraTS-PED-*.pt", "training-layout val .pt")
DATA = os.path.dirname(first_pt)
import json
val = json.load(open(f"{REPO}/results/v18-12/splits_v18.json"))["val_ids"]
missing = [v for v in val if not os.path.exists(f"{DATA}/{v}")]
print(f"DATA={DATA} ({len(val)} val ids, {len(missing)} missing)", flush=True)
if missing:
    sys.exit(f"ERROR: val cases missing from DATA: {missing[:5]}")

# 3. Run dual-GPU evaluation (GPU0=gated, GPU1=ungated)
env = dict(
    os.environ,
    REPO=REPO,
    DATA=DATA,
    WORK=WORK,
    RUN="results/v18-12",
    CKPT="results/v18-12/resume_checkpoint_v18.pt",
    SPLITS="results/v18-12/splits_v18.json",
)
sh(f"bash {runner} 2>&1 | tee {WORK}/eval.log", env=env)
sh(f"ls -la {WORK}/eval_small.tgz && tar tzf {WORK}/eval_small.tgz | wc -l")  # wc reads all: no SIGPIPE under pipefail
sh(f"rm -rf {REPO}")  # keep eval/preds*: needed for CPU-side analysis without a GPU re-run
