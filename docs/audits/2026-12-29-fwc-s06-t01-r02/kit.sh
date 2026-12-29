#!/bin/bash
set -eo pipefail
umask 077
test ! -e "logs/fwc_s06_t01/r02/started"
export HOME_LOCAL="$PWD/logs/fwc_s06_t01/r02/kit"
mkdir -p "$HOME_LOCAL"
export XDG_CACHE_HOME="$HOME_LOCAL/cache" XDG_DATA_HOME="$HOME_LOCAL/data" XDG_CONFIG_HOME="$HOME_LOCAL/config"
bash "$(dirname "$0")/run.sh" native
test -f "logs/fwc_s06_t01/r02/finished"
