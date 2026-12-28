#!/bin/bash
set -eo pipefail
here=$(dirname "$0")
source docs/audits/2026-12-28-fwc-s04-t03-r01/env.sh
unset S05_OUT S05_LOCAL
export PYTHONPATH="$PWD/${here/t02/t01}:$PWD/docs/audits/2026-12-28-fwc-s04-t04-r01:$PWD/$A:$PYTHONPATH"
export NUMEXPR_NUM_THREADS=1
export T02_DIR=${T02_DIR:-logs/fwc_s05_t02}
nice -n 15 ./isaaclab.sh -p "$here/$1.py" "${@:2}"
