#!/bin/bash
set -eu
source docs/audits/2026-12-28-fwc-s03-t03/env.sh
A=$T-r02
L=logs/fwc_r02
mkdir -p "$L"
for job in "$@"; do
    if test -f "$L/$job/DONE"; then continue; fi
    test ! -e "$L/$job"
    (
        rc=0
        ./isaaclab.sh -p "$A/run.py" "$job" > "$L/$job.log" 2>&1 || rc=$?
        echo "$rc" > "$L/$job.exit"
        test "$rc" = 0 && test -f "$L/$job/DONE"
    ) &
    pids+=($!)
    sleep 2
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
