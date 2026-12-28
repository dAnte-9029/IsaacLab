set -eu
source docs/audits/2026-12-28-fwc-s03-t03/env.sh
lib=$(echo $CONDA_PREFIX/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-*)
export PYTHONPATH=$lib:$PYTHONPATH LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$lib/bin:$lib/bin/deps:$lib/../../kit:${LD_LIBRARY_PATH:-}
./isaaclab.sh -p -m pytest -q -rs -p no:cacheprovider "$T/check.py" "$D/test_audit.py" tests/test_tail_aero.py tests/test_tail_geometry.py tests/test_c1a.py
