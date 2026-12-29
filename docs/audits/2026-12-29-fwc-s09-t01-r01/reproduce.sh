#!/usr/bin/env bash
set -euo pipefail
[[ ${CONDA_PREFIX##*/} == env_isaaclab ]]
export TERM=xterm OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
dir=docs/audits/2026-12-29-fwc-s09-t01-r01
case "${1:-check}" in
    check) ./isaaclab.sh -p "$dir/synthetic.py" ;;
    offline) ./isaaclab.sh -p "$dir/run.py" ;;
    *) exit 2 ;;
esac
