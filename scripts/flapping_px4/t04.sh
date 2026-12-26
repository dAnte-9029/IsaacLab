#!/bin/bash
set -eu
export TERM=xterm CONDA_PREFIX=$HOME/anaconda3/envs/env_isaaclab
export PATH=$CONDA_PREFIX/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/source/flapping_bot:$PWD/source/isaaclab:$PWD/source/isaaclab_assets:$PWD/scripts/flapping_px4"
export T04_ROOT="${T04_ROOT:-logs/t04_r01}"
[[ "$T04_ROOT" == logs/* && "$T04_ROOT" != *..* ]]
mkdir -p "$T04_ROOT"
export MPLCONFIGDIR="$PWD/$T04_ROOT/mpl"
./isaaclab.sh -p scripts/flapping_px4/t04_"$1".py "${@:2}"
