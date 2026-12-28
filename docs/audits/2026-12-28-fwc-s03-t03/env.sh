source docs/audits/2026-12-28-fwc-s03-t02/env.sh
T=${D%2}3
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/$T:$PYTHONPATH"
