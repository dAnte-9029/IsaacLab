#!/bin/bash
set -eo pipefail
umask 077
source docs/audits/2026-12-28-fwc-s04-t03-r01/env.sh
here=$(dirname "$0")
export PYTHONPATH="$PWD/${here%2}1:$PYTHONPATH"
export PYTHONPATH="$PWD/docs/audits/2026-12-28-fwc-s05-t01-r01:$PWD/docs/audits/2026-12-29-fwc-s05-t03-r01:$PWD/docs/audits/2026-12-28-fwc-s04-t04-r01:$PWD/$A:$PYTHONPATH"
export NUMEXPR_NUM_THREADS=1 MPLCONFIGDIR=$PWD/logs/fwc_s06_t01/r02/mpl
mkdir -p logs/fwc_s06_t01
nice -n 15 ./isaaclab.sh -p "$here/$1.py" "${@:2}"
