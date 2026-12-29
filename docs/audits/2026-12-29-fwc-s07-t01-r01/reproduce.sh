#!/usr/bin/env bash
set -euo pipefail
[[ ${CONDA_PREFIX##*/} == env_isaaclab ]]
dir=docs/audits/2026-12-29-fwc-s07-t01-r01
export TERM=xterm OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset FWC_S07_OUTPUT
./isaaclab.sh -p "$dir/test_readout.py"
./isaaclab.sh -p "$dir/checks.py"
case "${1:-verify}" in
    verify) ;;
    offline) FWC_S07_OUTPUT=recomputed ./isaaclab.sh -p "$dir/study.py" ;;
    *) exit 2 ;;
esac
