#!/usr/bin/env bash
# Run from the historical IsaacLab worktree root, with its compiled native extension.
set -euo pipefail
source /home/zn/anaconda3/bin/activate env_isaaclab
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
s=scripts/flapping_px4
export PYTHONPATH="$PWD/source/flapping_bot:$PWD/source/isaaclab:$PWD/source/isaaclab_assets:$PWD/$s${PYTHONPATH:+:$PYTHONPATH}"
export C0_OUT="$PWD/logs/c0_$(date +%Y%m%d_%H%M%S)"
mkdir "$C0_OUT"
echo "$C0_OUT"
old="$C0_OUT/historical"
mkdir "$old"
git archive 4303c1ad69ced0952263fb9809b7864b093a3292 source/flapping_bot/flapping_bot source/flapping_bot/config | tar -x -C "$old"
ln -s "$PWD/source/flapping_bot/native_extensions" "$old/source/flapping_bot/native_extensions"
ln -s "$PWD/source/isaaclab_assets" "$old/source/isaaclab_assets"
ln -s "$PWD/outputs_DeLaurier" "$old/outputs_DeLaurier"
PYTHONPATH="$old/source/flapping_bot:$PYTHONPATH" ./isaaclab.sh -p "$s/run_c0.py" --short --output "$C0_OUT/before" >"$C0_OUT/before.log" 2>&1
test -s "$C0_OUT/before/eight.npz"
./isaaclab.sh -p "$s/run_c0.py" --output "$C0_OUT/fixed" >"$C0_OUT/fixed.log" 2>&1
test -s "$C0_OUT/fixed/long.npz"
./isaaclab.sh -p "$s/c0_analysis.py" "$C0_OUT" | tee "$C0_OUT/analysis.log"
./isaaclab.sh -p -m pytest -q tests/test_control_aero_3d.py tests/test_periodic_control_aero_analysis.py tests/test_c0.py tests/*action_contract*.py | tee "$C0_OUT/tests.log"
PYTHONPATH='' /home/zn/anaconda3/envs/flap-train-gpu/bin/python "$s/c0_train.py" "$C0_OUT/train" | tee "$C0_OUT/train.log"
./isaaclab.sh -p "$s/c0_summary.py" "$C0_OUT"
