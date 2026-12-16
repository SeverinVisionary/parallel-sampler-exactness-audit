#!/bin/bash
# Launch SJD-PAC G3 through the Colab CLI. Usage: bash run_g3.sh cpu | bash run_g3.sh gpu SHARD (a|b|c|d)
# Run-once: refuses if RUN_STATUS_G3.json marks the shard (or the whole run) DONE. `colab run` releases the VM.
set -uo pipefail
cd "$(dirname "$0")"
MODE=${1:?cpu|gpu}; SHARD=${2:-}   # SHARD = a|b|c|d (48 images each)
python3 - "$MODE" "$SHARD" <<'P' || exit 1
import json, sys
s = json.load(open("RUN_STATUS_G3.json"))
mode, shard = sys.argv[1], sys.argv[2]
if s["status"] == "DONE" or (mode == "gpu" and s.get("shards", {}).get(shard) == "DONE"):
    print("G3 already DONE for", shard or mode, "- not re-running"); sys.exit(1)
P
grep -q '^RUN_STATUS = "NOT_DONE"' g3_run.py || { echo "g3_run.py guard says DONE"; exit 1; }
mkdir -p results
TAG=$MODE${SHARD:+_$SHARD}
date -u +%Y-%m-%dT%H:%MZ > results/g3_$TAG.launch_utc
if [ "$MODE" = cpu ]; then
  colab run --timeout 900 g3_run.py cpu 2>&1 | tee results/g3_$TAG.log
else
  colab run --gpu L4 --timeout 1800 g3_run.py gpu "$SHARD" > results/g3_$TAG.log 2>&1
fi
grep '^RESULT_JSON ' results/g3_$TAG.log | tail -1 | sed 's/^RESULT_JSON //' > results/g3_$TAG.json
echo "saved results/g3_$TAG.json ($(wc -c < results/g3_$TAG.json) bytes); images: $(grep -c '^RESULT_IMG ' results/g3_$TAG.log)"
