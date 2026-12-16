#!/bin/bash
# Launch SJD-PAC G2 through the Colab CLI. Usage: bash run_g2.sh cpu | bash run_g2.sh gpu LOOK (1|2)
# Run-once: refuses if RUN_STATUS_G2.json marks the shard (or the whole run) DONE. `colab run` releases the VM.
set -uo pipefail
cd "$(dirname "$0")"
MODE=${1:?cpu|gpu}; SHARD=${2:-}   # SHARD = look number
python3 - "$MODE" "$SHARD" <<'P' || exit 1
import json, sys
s = json.load(open("RUN_STATUS_G2.json"))
mode, shard = sys.argv[1], sys.argv[2]
if s["status"] == "DONE" or (mode == "gpu" and s.get("looks", {}).get(shard) == "DONE"):
    print("G2 already DONE for", shard or mode, "- not re-running"); sys.exit(1)
P
grep -q '^RUN_STATUS = "NOT_DONE"' g2_run.py || { echo "g2_run.py guard says DONE"; exit 1; }
mkdir -p results
TAG=$MODE${SHARD:+_$SHARD}
date -u +%Y-%m-%dT%H:%MZ > results/g2_$TAG.launch_utc
if [ "$MODE" = cpu ]; then
  colab run --timeout 900 g2_run.py cpu 2>&1 | tee results/g2_$TAG.log
else
  colab run --gpu L4 --timeout 1800 g2_run.py gpu "$SHARD" > results/g2_$TAG.log 2>&1
fi
grep '^RESULT_JSON ' results/g2_$TAG.log | tail -1 | sed 's/^RESULT_JSON //' > results/g2_$TAG.json
echo "saved results/g2_$TAG.json ($(wc -c < results/g2_$TAG.json) bytes); images: $(grep -c '^RESULT_IMG ' results/g2_$TAG.log)"
