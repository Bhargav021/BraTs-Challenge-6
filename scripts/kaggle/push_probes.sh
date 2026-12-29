#!/usr/bin/env bash
# Build the private probes-pkg dataset and push probe kernels (docs/PROBE-PROTOCOL.md).
#   push_probes.sh pkg            build the package and upload it (new dataset or new version)
#   push_probes.sh smoke|A|B|G|smoke2|2A|2B    push that kernel
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "${1:-}" =~ ^(pkg|smoke|A|B|G|smoke2|2A|2B)$ ]] || { echo "usage: $0 pkg|smoke|A|B|G|smoke2|2A|2B" >&2; exit 2; }
UP=../kaggle_upload; U=lbhargav0914; P=$UP/probes-pkg
if [ "$1" = pkg ]; then
  T=$(mktemp -d); mkdir -p "$P" "$T/ep095_preds"
  cp -r --parents Evals/src src codebase/Bratsv18.py configs/splits.json configs/probes experiments/probes2/cc_bank.pt "$T/"
  S=experiments/b0/selection_d018/sel; cp -r $S/train/preds "$T/ep095_preds/train"; cp -r $S/ep095/preds "$T/ep095_preds/val"
  tar czf "$P/pkg.tgz" --exclude=__pycache__ -C "$T" .
  echo "{\"title\": \"probes-pkg\", \"id\": \"$U/probes-pkg\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" > "$P/dataset-metadata.json"
  if kaggle datasets status $U/probes-pkg >/dev/null 2>&1; then kaggle datasets version -p "$P" -m "$(sha256sum "$P/pkg.tgz" | cut -c1-12)"
  else kaggle datasets create -p "$P"; fi
else
  k=$(echo "$1" | tr A-Z a-z); K=$UP/probes-$k-kernel; mkdir -p "$K"
  sed "s/^KIND = .*/KIND = \"$1\"/" scripts/kaggle/probes.py > "$K/probes-$k.py"
  cat > "$K/kernel-metadata.json" <<J
{"id": "$U/probes-$k", "title": "probes-$k", "code_file": "probes-$k.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_tpu": false, "enable_internet": false, "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["$U/probes-pkg", "$U/b0-snapshots-50-100", "$U/brats-cache-v2-a0"],
 "kernel_sources": [], "competition_sources": [], "model_sources": []}
J
  kaggle kernels push -p "$K"
fi
