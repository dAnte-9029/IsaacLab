#!/usr/bin/env bash
set -eu
source docs/audits/2026-12-28-fwc-s03-t02/env.sh
lib=$(echo $CONDA_PREFIX/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-*)
export PYTHONPATH=$lib:$PYTHONPATH LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$lib/bin:$lib/bin/deps:$lib/../../kit:${LD_LIBRARY_PATH:-};
./isaaclab.sh -p -m pytest -q -p no:cacheprovider "$D/test_audit.py" tests/test_tail_aero.py tests/test_tail_geometry.py
