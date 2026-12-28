#!/bin/bash
set -eu
test "${CONDA_PREFIX##*/}" = env_isaaclab
export TERM=xterm OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$PWD/scripts/flapping_px4:$PWD/docs/audits/2026-12-28-fwc-s03-t04-r01:$PWD/docs/audits/2026-12-28-fwc-s03-t03-r02:$PWD/source/flapping_bot:${PYTHONPATH:-}
D=$(dirname "$0")
mkdir -p logs/fwc_s04_t01
for f in "${@:-all}"; do
    if [[ $f == all ]]; then
        bash "$0" qualify test replay summarize detail check
    else
        ./isaaclab.sh -p "$D/$f.py"
    fi
done
