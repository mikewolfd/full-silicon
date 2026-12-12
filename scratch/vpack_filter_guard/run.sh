#!/bin/sh
set -eu
for chip in "M4 Pro" M5; do
  printf '%s %s ' "$chip" "$2"
  .venv/bin/fast-worker submit --profile bench --cpu-cores 4 --cpu-threads 4 --quiesce headroom --queue vc72-cpu --workload-class cpu_compute -e FAST_SILICON_CPU_ONLY=1 --require "chip=$chip" --sync bundle --cwd "$PWD" --token-file "$HOME/.local/state/fast-worker/token" --label "fs-jray-$2" --est-sec "${3:-12}" --timeout-sec 440 --mem-gb 4 --bundle-include 'scripts/bench_lib/*.py' --bundle-include 'packages/fast-shared/src/fast_shared/**' --bundle-include 'packages/fast-shared/pyproject.toml' --bundle-include 'scripts/bench_vpack*.py' --bundle-include 'scratch/vpack_filter_guard/*.py' --artifact guard.json -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 -e VECLIB_MAXIMUM_THREADS=4 -e PYTHONPATH=packages/fast-shared/src:scripts:. -- .venv/bin/python "scratch/vpack_filter_guard/$1" "$2"
done
