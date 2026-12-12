#!/bin/sh
set -eu
for chip in M5 'M4 Pro'; do
.venv/bin/fast-worker submit --profile bench --queue vc72-cpu --workload-class cpu_compute --quiesce headroom --cpu-cores 4 --cpu-threads 4 -e FAST_SILICON_CPU_ONLY=1 -e OMP_NUM_THREADS=4 -e VECLIB_MAXIMUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 --sync bundle --token-file "$HOME/.local/state/fast-worker/token" --require "chip=$chip" --cwd "$PWD" --bundle-include 'scripts/bench_lib/*.py' --bundle-include 'scripts/bench_vpack*.py' --bundle-include 'packages/fast-shared/src/fast_shared/**' --bundle-include 'packages/fast-shared/pyproject.toml' --bundle-include 'scratch/vpack_siftmax_profile/check.py' --artifact result.json -e PYTHONPATH=packages/fast-shared/src:scripts:. --label siftmax-profile --est-sec 100 --timeout-sec 600 --mem-gb 2 -- .venv/bin/python scratch/vpack_siftmax_profile/check.py "$1/legal.npz"
done
