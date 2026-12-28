#!/bin/bash
set -eu
source docs/audits/2026-12-28-fwc-s03-t04-r01/env.sh
mkdir -p "$L"
for speed in 8.7 9.25; do
    pids=()
    for variant in S0 Q E+ E- Qr; do
        job=$L/${speed}_$variant
        if test -e "$job" || test -e "$job.log"; then continue; fi
        (
            rc=0
            start=$(date +%s)
            ./isaaclab.sh -p "$D/run_batch.py" "$speed" "$variant" > "$job.log" 2>&1 || rc=$?
            echo "$start $(date +%s) $rc" > "$job.exit"
            test "$rc" = 0 && test -f "$job/DONE"
        ) &
        pids+=($!)
        sleep 5
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if test "$status" != 0; then exit 1; fi
done
