#!/bin/bash
# Run from repository root, after checking that no S05 job is active.
set -eo pipefail
here=$(dirname "$0")
export S05_LOCAL=logs/fwc_s05_t01_reproduction
export S05_OUT=$S05_LOCAL/tables
mkdir "$S05_LOCAL"
mkdir "$S05_OUT"
replay_stage() {
    bash "$here/run.sh" "$@"
}
replay_stage index
replay_stage prepare
replay_stage support_check
replay_stage native check
replay_stage support_table
replay_stage native pilot
replay_stage pilot
replay_stage native fit
replay_stage score
replay_stage native eval
replay_stage native extra
replay_stage baseline
replay_stage evaluate pilot eval extra
replay_stage native drive
replay_stage evaluate drive
replay_stage verify
replay_stage stats
replay_stage extra_tables
replay_stage curves
replay_stage instruments
replay_stage diagnosis
