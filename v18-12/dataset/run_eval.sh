#!/usr/bin/env bash
# Runs /evaluate-run steps 3-6 for v18-12 on dual T4 GPUs (GPU0=gated, GPU1=ungated).
# DATA must be the training-layout cache (InputScans_Final, (D,240,155)); infer.py refuses anything else.
set -euo pipefail
REPO=${REPO:-/kaggle/working/repo}
DATA=${DATA:?set DATA to the brats-ped-val-trainlayout mount}
WORK=${WORK:-/kaggle/working}
RUN=${RUN:-results/v18-12}
CKPT=${CKPT:-$RUN/resume_checkpoint_v18.pt}
SPLITS=${SPLITS:-$RUN/splits_v18.json}
OUT=$WORK/eval
cd "$REPO"

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
echo "[gpu] visible CUDA devices: $NGPU"
[ "$NGPU" -ge 2 ] || { echo "ERROR: expected 2 T4 GPUs for parallel inference, got $NGPU"; exit 1; }

mkdir -p "$OUT"
rm -f "$OUT/.rc1" "$OUT/.rc2"
( set +e; CUDA_VISIBLE_DEVICES=0 python -m src.infer --ckpt "$CKPT" --splits "$SPLITS" --data-dir "$DATA" --out-dir "$OUT/preds" --device cuda > "$OUT/infer_gated.log" 2>&1; echo $? > "$OUT/.rc1" ) &
P1=$!
( set +e; CUDA_VISIBLE_DEVICES=1 python -m src.infer --ckpt "$CKPT" --splits "$SPLITS" --data-dir "$DATA" --out-dir "$OUT/preds_nogate" --device cuda --no-gate > "$OUT/infer_nogate.log" 2>&1; echo $? > "$OUT/.rc2" ) &
P2=$!

touch "$OUT/infer_gated.log" "$OUT/infer_nogate.log"
python - "$OUT" <<'PY'
import os, sys, time

out = sys.argv[1]
done_files = [os.path.join(out, f".rc{i}") for i in (1, 2)]
streams = [
    ("[gated   GPU0] ", os.path.join(out, "infer_gated.log")),
    ("[nogate  GPU1] ", os.path.join(out, "infer_nogate.log")),
]
pos = {path: 0 for _, path in streams}

def drain():
    for tag, path in streams:
        if not os.path.exists(path):
            continue
        with open(path, "r", errors="replace") as fh:
            fh.seek(pos[path])
            for line in fh:
                print(f"{tag}{line}", end="", flush=True)
            pos[path] = fh.tell()

while not all(os.path.exists(f) for f in done_files):
    drain()
    time.sleep(2)
drain()
PY

wait "$P1" "$P2"
[ "$(cat "$OUT/.rc1")" -eq 0 ] && [ "$(cat "$OUT/.rc2")" -eq 0 ] || { echo "PARALLEL STAGE FAILED"; exit 1; }
rm -f "$OUT/.rc1" "$OUT/.rc2"

python -m src.metrics.evaluate --pred-dir "$OUT/preds" --out-dir "$OUT"
python -m src.metrics.evaluate --pred-dir "$OUT/preds_nogate" --out-dir "$OUT/nogate"
cp "$OUT/preds/meta.json" "$OUT/meta.json"
python -m src.diagnose --run-dir "$RUN" --out-dir "$OUT" --scorecard "$OUT/scorecard.json" --scorecard-nogate "$OUT/nogate/scorecard.json"
tar czf "$WORK/eval_small.tgz" -C "$WORK" eval  # preds are ~2 MB per arm: keep them for CPU-side analysis
echo EVAL_DONE
