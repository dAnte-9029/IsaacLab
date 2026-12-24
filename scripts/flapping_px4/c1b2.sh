#!/usr/bin/env bash
# From repository root in env_isaaclab. Each stage creates a fresh output directory.
set -euo pipefail
: "${CONDA_PREFIX:?Activate env_isaaclab}"
[[ ${CONDA_PREFIX##*/} == env_isaaclab ]]
export TERM=xterm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/source/flapping_bot:$PWD/source/isaaclab:$PWD/source/isaaclab_assets:$PWD/scripts/flapping_px4${PYTHONPATH:+:$PYTHONPATH}"
out=${1:?new root}
stage=${2:?8.7, 9.25 or analyze}
if [[ $stage == analyze ]]; then
    exec ./isaaclab.sh -p scripts/flapping_px4/c1b2_analyze.py "$out"
fi
[[ $stage == 8.7 || $stage == 9.25 ]]
mkdir -p "$out"
pids=()
for mode in inner heading line; do
    path="$out/$stage-$mode"
    [[ ! -e "$path" && ! -e "$path.log" ]]
done
for mode in inner heading line; do
    path="$out/$stage-$mode"
    ./isaaclab.sh -p scripts/flapping_px4/run_c1b2.py --mode "$mode" --speed "$stage" --output "$path" >"$path.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
for mode in inner heading line; do test -f "$out/$stage-$mode/DONE" || status=1; done
exit "$status"
