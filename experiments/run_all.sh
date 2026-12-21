#!/bin/sh
# SMOKE=1 runs two recordings per experiment
cd "$(dirname "$0")"; export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONSAFEPATH; PY=${PY:-python3}
for e in e6_layered e5_null_integrity e3_informed e4_collusion e2_sweeps e1_main e7_share_removal; do $PY $e.py > ../results/${SMOKE:+smoke_}$e.log 2>&1 || echo "FAILED $e"; done
