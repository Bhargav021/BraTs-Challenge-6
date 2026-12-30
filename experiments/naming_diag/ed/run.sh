#!/bin/bash
cd /home/bhargav/BraTS2025/BraTs-Challenge-6; export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/Evals:$PWD/experiments/naming_diag OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=$1; shift; nice -n 19 .venv-eval/bin/python -u /tmp/claude-1000/s/401049168869/scratchpad/ed/$s.py "$@" 2>&1 | tee /tmp/claude-1000/s/401049168869/scratchpad/ed/$s$1.log
