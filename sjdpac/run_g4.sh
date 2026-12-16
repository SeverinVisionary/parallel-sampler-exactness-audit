#!/bin/bash
# Launch SJD-PAC G4 through the Colab CLI. Usage: bash run_g4.sh cpu | bash run_g4.sh gpu SHARD (a|b|c)
# Run-once: refuses if RUN_STATUS_G4.json marks the shard (or the whole run) DONE. `colab run` releases the VM.
set -uo pipefail
cd "$(dirname "$0")"
MODE=${1:?cpu|gpu}; SHARD=${2:-}   # SHARD = a|b|c (48 images each)
python3 - "$MODE" "$SHARD" <<'P' || exit 1
import json, sys
s = json.load(open("RUN_STATUS_G4.json"))
mode, shard = sys.argv[1], sys.argv[2]
if s["status"] == "DONE" or (mode == "gpu" and s.get("shards", {}).get(shard) == "DONE"):
    print("G4 already DONE for", shard or mode, "- not re-running"); sys.exit(1)
P
grep -q '^RUN_STATUS = "NOT_DONE"' g4_run.py || { echo "g4_run.py guard says DONE"; exit 1; }
mkdir -p results
TAG=$MODE${SHARD:+_$SHARD}
# custody: never overwrite an earlier attempt; move it aside as .attemptN (review finding 6)
if [ -e results/g4_$TAG.log ]; then
  n=1; while [ -e results/g4_$TAG.attempt$n.log ]; do n=$((n+1)); done
  mv results/g4_$TAG.log results/g4_$TAG.attempt$n.log
  [ -e results/g4_$TAG.json ] && mv results/g4_$TAG.json results/g4_$TAG.attempt$n.json
fi
date -u +%Y-%m-%dT%H:%MZ > results/g4_$TAG.launch_utc
if [ "$MODE" = cpu ]; then
  colab run --timeout 900 g4_run.py cpu 2>&1 | tee results/g4_$TAG.log
else
  colab run --gpu L4 --timeout 1800 g4_run.py gpu "$SHARD" > results/g4_$TAG.log 2>&1
fi
grep '^RESULT_JSON ' results/g4_$TAG.log | tail -1 | sed 's/^RESULT_JSON //' > results/g4_$TAG.json
echo "saved results/g4_$TAG.json ($(wc -c < results/g4_$TAG.json) bytes); images: $(grep -c '^RESULT_IMG ' results/g4_$TAG.log)"
