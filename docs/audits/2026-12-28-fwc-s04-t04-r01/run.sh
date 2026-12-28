#!/bin/bash
set -eo pipefail
source docs/audits/2026-12-28-fwc-s04-t03-r01/env.sh
export PYTHONPATH="$PWD/$A:$PYTHONPATH"
export START_NS=$(date +%s%N)
nice -n 8 ./isaaclab.sh -p "$(dirname "$0")/$1.py" "${@:2}"
