#!/bin/bash
# Launch PURE2 through the Colab CLI: bash run_pure2.sh. Run-once: refuses if RUN_STATUS_PURE2.json marks it DONE.
# `colab run --timeout` is the hard watchdog (releases the VM); the script also self-caps at 2280 s.
set -uo pipefail
cd "$(dirname "$0")"
python3 -c 'import json,sys; s=json.load(open("RUN_STATUS_PURE2.json")); sys.exit(1 if s["status"]=="DONE" else 0)' \
  || { echo "PURE2 already DONE - not re-running"; exit 1; }
grep -q '^RUN_STATUS = "NOT_DONE"' pure2_run.py || { echo "pure2_run.py guard says DONE"; exit 1; }
mkdir -p results
TAG=gpu_m
if [ -e results/pure2_$TAG.log ]; then
  n=1; while [ -e results/pure2_$TAG.attempt$n.log ]; do n=$((n+1)); done
  mv results/pure2_$TAG.log results/pure2_$TAG.attempt$n.log
fi
date -u +%Y-%m-%dT%H:%MZ > results/pure2_$TAG.launch_utc
colab run --gpu A100 --timeout 2400 pure2_run.py gpu m > results/pure2_$TAG.log 2>&1; rc=$?
echo "colab run exit $rc" >> results/pure2_$TAG.log
grep '^RESULT_JSON ' results/pure2_$TAG.log | tail -1 | sed 's/^RESULT_JSON //' > results/pure2_$TAG.json
echo "saved results/pure2_$TAG.json ($(wc -c < results/pure2_$TAG.json) bytes); images: $(grep -c '^RESULT_IMG ' results/pure2_$TAG.log)"
