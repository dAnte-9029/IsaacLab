#!/usr/bin/env bash
# From repository root in env_isaaclab. Each stage creates a fresh output directory.
set -euo pipefail
: "${CONDA_PREFIX:?Activate env_isaaclab}"
[[ ${CONDA_PREFIX##*/} == env_isaaclab ]]
export TERM=xterm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/source/flapping_bot:$PWD/source/isaaclab:$PWD/source/isaaclab_assets:$PWD/scripts/flapping_px4${PYTHONPATH:+:$PYTHONPATH}"

out=${1:?Specify new results root}
stage=${2:?probe, diff, coord, transfer or analyze}
mode=$stage
speed=8.7
case $stage in
    probe|diff|coord) ;;
    transfer) mode=diff; speed=9.25 ;;
    analyze) exec ./isaaclab.sh -p scripts/flapping_px4/c1b_analyze.py "$out" "${3:-logs/c1a_1222}" ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
[[ ! -e $out/$stage ]]
./isaaclab.sh -p scripts/flapping_px4/run_c1b.py --mode "$mode" --speed "$speed" --output "$out/$stage"
test -f "$out/$stage/DONE"
