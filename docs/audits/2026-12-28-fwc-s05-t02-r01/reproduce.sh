#!/bin/bash
# Repository root, T01 archive and original E5 development cache required.
set -eo pipefail
here=$(dirname "$0")
export T02_DIR=${T02_DIR:-logs/fwc_s05_t02_reproduction}
mkdir "$T02_DIR"
mkdir "$T02_DIR/tables"
stage() {
    bash "$here/run.sh" "$@"
}
stage analysis old
stage worker fit
stage analysis choose
stage worker nm
stage worker g
stage analysis collect
stage summarize
stage checks
stage coupling
stage figure
