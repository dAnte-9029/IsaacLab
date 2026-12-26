#!/usr/bin/env bash
# From the repository root, in the configured env_isaaclab environment.
set -euo pipefail
[[ "${CONDA_PREFIX##*/}" == env_isaaclab ]]
export T02_ROOT="${1:?fresh working directory under logs required}"
[[ "$T02_ROOT" == logs/* && ! -e "$T02_ROOT" ]]
export T02_OUT="$T02_ROOT/summary"
mkdir "$T02_ROOT" "$T02_OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for step in data prepare drive motion stats extend conditional level show details; do
    ./isaaclab.sh -p "scripts/flapping_px4/t02_$step.py"
done
T02_LOCAL=1 ./isaaclab.sh -p -m pytest -q tests/test_t02.py
