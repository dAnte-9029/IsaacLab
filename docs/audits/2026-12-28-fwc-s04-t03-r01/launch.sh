#!/bin/bash
set -eu
source docs/audits/2026-12-28-fwc-s04-t03-r01/env.sh
mkdir -p "$L"
test "$(wc -l < "$A/pre.csv")" = 33
pids=()
for job in {9.25,8.7}-base-SPCnative {9.25,8.7}-final-SPCnative 9.25-final-J {9.25,8.7}-ramp-SPCnative; do
    if test -f "$L/$job/DONE"; then
        test "$(cat "$L/$job.exit")" = 0
        continue
    fi
    test ! -e "$L/$job" && test ! -e "$L/$job.log" || exit 1
    (
        rc=0
        nice -n 8 ./isaaclab.sh -p "$A/native.py" "$job" > "$L/$job.log" 2>&1 || rc=$?
        echo "$rc" > "$L/$job.exit"
        test "$rc" = 0 && test -f "$L/$job/DONE"
    ) &
    pids+=($!)
    sleep 4
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
