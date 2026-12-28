# Source from repository root
D=docs/audits/2026-12-28-fwc-s03-t02
export TERM=xterm CONDA_PREFIX="$HOME/anaconda3/envs/env_isaaclab" CONDA_DEFAULT_ENV=env_isaaclab
export PATH=$CONDA_PREFIX/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/source/flapping_bot:$PWD/source/isaaclab:$PWD/source/isaaclab_assets:$PWD/scripts/flapping_px4:$PWD/$D"
