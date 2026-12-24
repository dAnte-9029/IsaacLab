#!/usr/bin/env bash
# Run from the frozen 149e6c67 worktree with the C1A patch applied.
set -euo pipefail
source /home/zn/anaconda3/bin/activate env_isaaclab
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=scripts/flapping_px4
export PYTHONPATH="$PWD/source/flapping_bot:$PWD/source/isaaclab:$PWD/source/isaaclab_assets:$PWD/$s${PYTHONPATH:+:$PYTHONPATH}"
export C1A_OUT="${C1A_OUT:-$PWD/logs/c1a_$(date +%Y%m%d_%H%M%S)}"
r=$C1A_OUT
echo "$r"
run_stage() {
    local name=$1 mode=$2
    shift 2
    echo "Starting $name"
    ./isaaclab.sh -p "$s/run_c1a.py" --mode "$mode" --output "$r/$name" "$@" >"$r/$name.log" 2>&1
    test -f "$r/$name/DONE" || { cat "$r/$name/failure.txt"; return 1; }
}
if [[ ${1:-} != --analyze ]]; then
    mkdir "$r"
    if [[ ${1:-} != --sim-only ]];then
        PYTHONPATH='' /home/zn/anaconda3/envs/flap-train-gpu/bin/python "$s/c1a_train.py" "$r/obs" >"$r/train.log" 2>&1 &
        train=$!
    fi
    run_stage pre pre
    run_stage opt solve --solutions "$r/pre"
    run_stage solo solo --solutions "$r/opt" &
    solo=$!
    for speed in 9.25 8.7;do
        tag=925
        if [[ $speed == 8.7 ]];then tag=870;fi
        run_stage "baseline$tag" baseline --solutions "$r/opt" --speed "$speed" &
        batch=$!
        run_stage "trial$tag" trial --solutions "$r/opt" --speed "$speed"
        wait "$batch"
    done
    wait "$solo"
    if [[ -n ${train:-} ]];then wait "$train" || echo "Flight check unavailable, see train.log"; fi
fi
./isaaclab.sh -p "$s/c1a_analyze.py" "$r" | tee "$r/summary.log"
./isaaclab.sh -p "$s/c1a_review.py" "$r"
./isaaclab.sh -p -m pytest -q tests/test_c1a.py tests/test_control_aero_3d.py tests/test_periodic_control_aero_analysis.py tests/test_flapping_action_contract.py | tee "$r/tests.log"
