#!/bin/bash
# From repository root. Default is read-only with respect to native trajectories.
set -eu
source docs/audits/2026-12-28-fwc-s04-t02-r01/env.sh
mkdir -p "$L"
./isaaclab.sh -p "$A/test.py"
./isaaclab.sh -p "$A/pre.py"
if [[ ${1:-offline} == native ]]; then
    bash "$A/launch.sh" 9.25-final-{JCnative,JC50,V10} 8.7-final-{JCnative,JC50,J}
    bash "$A/launch.sh" {9.25,8.7}-{base,ramp}-JCnative
fi
for step in truth analysis review; do
    ./isaaclab.sh -p "$A/$step.py"
done
