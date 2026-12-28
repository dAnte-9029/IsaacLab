#!/bin/bash
set -eu
source docs/audits/2026-12-28-fwc-s04-t03-r01/env.sh
./isaaclab.sh -p "$A/test.py"
./isaaclab.sh -p "$A/pre.py"
if [[ ${1:-offline} == native ]]; then
    bash "$A/launch.sh"
fi
for step in truth study review_new; do
    ./isaaclab.sh -p "$A/$step.py"
done
