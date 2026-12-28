#!/bin/bash
set -eo pipefail
source docs/audits/2026-12-28-fwc-s04-t03-r01/env.sh
export PYTHONPATH="$PWD/docs/audits/2026-12-28-fwc-s04-t04-r01:$PWD/$A:$PYTHONPATH"
export NUMEXPR_NUM_THREADS=1
mkdir -p "${S05_LOCAL:-logs/fwc_s05_t01}"
nice -n 15 ./isaaclab.sh -p "$(dirname "$0")/$1.py" "${@:2}"
