#!/usr/bin/env bash
# Private datasets and kernels of docs/PROBE-PROTOCOL-3.md.
#   push_probes3.sh pkg       code and configs -> probes3-pkg (new dataset or new version)
#   push_probes3.sh weights   pretrained encoder -> resencl-openmind-mae
#   push_probes3.sh smoke3|P0F0..P0F4|EF0..EF4    push that kernel
#   push_probes3.sh P0F12                         two P0 folds in one kernel (about 7.5 h of the 12 h session; an E fold alone is about 5.2 h)
#   push_probes3.sh hbuild | hpkg                 half-data package (experiments/half_data): build it | build, check the frozen hash, upload
#   push_probes3.sh HF0..HF4|HF01                 half-data kernels (one or two folds)
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "${1:-}" =~ ^(pkg|weights|smoke3|P0F[0-4]{1,2}|EF[0-4]|hbuild|hpkg|HF[0-4]{1,2})$ ]] || { echo "usage: $0 pkg|weights|smoke3|P0F0..P0F4|P0F12|EF0..EF4|hbuild|hpkg|HF0..HF4|HF01" >&2; exit 2; }
UP=${UPLOAD_DIR:-../kaggle_upload}; U=lbhargav0914   # U owns the datasets; KERNEL_OWNER (accounts.py) owns the kernel
upload() {   # name, license, main file
  echo "{\"title\": \"$1\", \"id\": \"$U/$1\", \"licenses\": [{\"name\": \"$2\"}]}" > "$UP/$1/dataset-metadata.json"
  if kaggle datasets status "$U/$1" >/dev/null 2>&1; then kaggle datasets version -p "$UP/$1" -m "$(sha256sum "$3" | cut -c1-12)"
  else kaggle datasets create -p "$UP/$1"; fi
}
if [ "$1" = pkg ]; then
  ls configs/probes3/{P0,E}F{0..4}.yaml configs/cv5/fold{0..4}.json >/dev/null
  P=$UP/probes3-pkg; T=$(mktemp -d); mkdir -p "$P"
  cp -r --parents Evals/src src codebase/Bratsv18.py configs/cv5 configs/probes3 "$T/"
  tar czf "$P/pkg.tgz" --exclude=__pycache__ --exclude='*.md' -C "$T" .
  sha256sum codebase/Bratsv18.py "$P/pkg.tgz"
  upload probes3-pkg CC0-1.0 "$P/pkg.tgz"
elif [[ $1 = hbuild || $1 = hpkg ]]; then
  F=$PWD/experiments/half_data/FROZEN.sha256; P=$UP/halfdata-pkg; T=$(mktemp -d); mkdir -p "$P"
  if [ "$1" = hpkg ]; then sha256sum -c --quiet "$F"; fi
  cp -r --parents Evals/src src codebase/Bratsv18.py configs/cv5 configs/half_data "$T/"
  # fixed order, times and owner: the same files always give the same hash
  tar c --exclude=__pycache__ --exclude='*.md' --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --mode=u=rwX,go=rX -C "$T" . | gzip -n > "$P/pkg.tgz"
  (cd "$P" && sha256sum pkg.tgz)
  if [ "$1" = hpkg ]; then
    (cd "$P" && sha256sum -c --quiet "$(dirname "$F")/PKG.sha256")
    upload halfdata-pkg CC0-1.0 "$P/pkg.tgz"
  fi
elif [ "$1" = weights ]; then
  S=../pretrained/resencl_openmind_mae; P=$UP/resencl-openmind-mae; mkdir -p "$P"
  echo "7a847af785635335c00e711d16ff4d225d86ecd5992b14c059df2b520e3ee933  $S/checkpoint_final.pth" | sha256sum -c
  cp -lf $S/checkpoint_final.pth $S/adaptation_plan.json "$P/"
  upload resencl-openmind-mae CC-BY-4.0 "$P/checkpoint_final.pth"   # source: huggingface.co/MIC-DKFZ/ResEncL-OpenMind-MAE
else
  k=$(echo "$1" | tr A-Z a-z); K=$UP/probes3-$k-kernel; mkdir -p "$K"; W=
  D=probes3-pkg; if [[ $1 = HF* ]]; then D=halfdata-pkg; sha256sum -c --quiet experiments/half_data/FROZEN.sha256; fi
  [[ $1 = P0* || $1 = HF* ]] || W=", \"$U/resencl-openmind-mae\""
  sed "s/^KIND = .*/KIND = \"$1\"/" scripts/kaggle/probes3.py > "$K/probes3-$k.py"
  cat > "$K/kernel-metadata.json" <<J
{"id": "${KERNEL_OWNER:-$U}/probes3-$k", "title": "probes3-$k", "code_file": "probes3-$k.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_tpu": false, "enable_internet": false, "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["$U/$D", "$U/brats-cache-v2-a0"$W],
 "kernel_sources": [], "competition_sources": [], "model_sources": []}
J
  kaggle kernels push -p "$K"
fi
