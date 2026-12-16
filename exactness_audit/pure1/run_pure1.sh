#!/bin/bash
# Launch PURE1 through the Colab CLI. Usage: bash run_pure1.sh cpu | bash run_pure1.sh gpu SHARD (diag|a|f)
# Run-once: refuses if RUN_STATUS_PURE1.json marks the shard (or the run) DONE. `colab run` releases the VM.
set -uo pipefail
cd "$(dirname "$0")"
MODE=${1:?cpu|gpu}; SHARD=${2:-}
python3 - "$MODE" "$SHARD" <<'P' || exit 1
import json, sys
s = json.load(open("RUN_STATUS_PURE1.json"))
mode, shard = sys.argv[1], sys.argv[2]
if s["status"] == "DONE" or (mode == "gpu" and s.get("shards", {}).get(shard) == "DONE"):
    print("PURE1 already DONE for", shard or mode, "- not re-running"); sys.exit(1)
if mode == "gpu" and shard != "diag" and not s.get("frozen"):
    print("PURE1 not preregistered/frozen yet: only the diag shard may run"); sys.exit(1)
P
grep -q '^RUN_STATUS = "NOT_DONE"' pure1_run.py || { echo "pure1_run.py guard says DONE"; exit 1; }
if [ -e FREEZE_PURE1.sha256 ]; then shasum -a 256 -c FREEZE_PURE1.sha256 --quiet || { echo "frozen files changed"; exit 1; }; fi
mkdir -p results
TAG=$MODE${SHARD:+_$SHARD}
if [ -e results/pure1_$TAG.log ]; then   # custody: never overwrite an earlier attempt
  n=1; while [ -e results/pure1_$TAG.attempt$n.log ]; do n=$((n+1)); done
  mv results/pure1_$TAG.log results/pure1_$TAG.attempt$n.log
  [ -e results/pure1_$TAG.json ] && mv results/pure1_$TAG.json results/pure1_$TAG.attempt$n.json
fi
date -u +%Y-%m-%dT%H:%MZ > results/pure1_$TAG.launch_utc
if [ "$MODE" = cpu ]; then
  colab run --timeout 900 pure1_run.py cpu 2>&1 | tee results/pure1_$TAG.log
else
  colab run --gpu A100 --timeout 1800 pure1_run.py gpu "$SHARD" > results/pure1_$TAG.log 2>&1; rc=$?
  echo "colab run exit $rc" >> results/pure1_$TAG.log
fi
grep '^RESULT_JSON ' results/pure1_$TAG.log | tail -1 | sed 's/^RESULT_JSON //' > results/pure1_$TAG.json
echo "saved results/pure1_$TAG.json ($(wc -c < results/pure1_$TAG.json) bytes); images: $(grep -c '^RESULT_IMG ' results/pure1_$TAG.log)"
