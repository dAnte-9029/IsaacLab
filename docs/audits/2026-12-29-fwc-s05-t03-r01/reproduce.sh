#!/bin/bash
# For a fresh archive only. Never rerun an existing simulation.
set -euo pipefail
here=$(dirname "$0")
archive=logs/fwc_s05_t03
mkdir "$archive"
run_stage() {
    bash "$here/run.sh" "$@"
}
run_stage direction
run_stage measure old
run_stage measure wind
run_stage groups
run_stage native_run nm > "$archive/nm.log" 2>&1
run_stage check_nm
run_stage decision
if grep -q '"transfer": true' "$archive/decision.json"; then
    run_stage native_run transfer > "$archive/g.log" 2>&1
    run_stage commands
    run_stage verify
    run_stage plot
fi
run_stage export
