#!/usr/bin/env bash
# From repository root in env_isaaclab. Each stage creates a fresh output directory.
set -euo pipefail
: "${CONDA_PREFIX:?Activate env_isaaclab}"
[[ ${CONDA_PREFIX##*/} == env_isaaclab ]]
export TERM=xterm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/source/flapping_bot:$PWD/source/isaaclab:$PWD/source/isaaclab_assets:$PWD/scripts/flapping_px4${PYTHONPATH:+:$PYTHONPATH}"
out=${1:?new root}
shift
if [[ $1 == analyze ]]; then
    exec ./isaaclab.sh -p scripts/flapping_px4/c1b3_analyze.py "$out"
fi
mkdir -p "$out"
for job; do
    [[ ! -e "$out/$job" && ! -e "$out/$job.log" ]]
done
pids=()
for job; do
    ./isaaclab.sh -p scripts/flapping_px4/run_c1b3.py --mode "${job#*-}" --speed "${job%-*}" --output "$out/$job" > "$out/$job.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
for job; do test -f "$out/$job/DONE" || status=1; done
exit "$status"
