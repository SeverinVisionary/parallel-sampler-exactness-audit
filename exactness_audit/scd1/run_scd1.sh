#!/bin/bash
# Launch SCD1 through the Colab CLI. Usage: bash run_scd1.sh cpu | bash run_scd1.sh gpu SHARD (diag|a|b|f)
# Run-once: refuses if RUN_STATUS_SCD1.json marks the shard (or the whole run) DONE. `colab run` releases the VM.
set -uo pipefail
cd "$(dirname "$0")"
MODE=${1:?cpu|gpu}; SHARD=${2:-}
python3 - "$MODE" "$SHARD" <<'P' || exit 1
import json, sys
s = json.load(open("RUN_STATUS_SCD1.json"))
mode, shard = sys.argv[1], sys.argv[2]
if s["status"] == "DONE" or (mode == "gpu" and s.get("shards", {}).get(shard) == "DONE"):
    print("SCD1 already DONE for", shard or mode, "- not re-running"); sys.exit(1)
P
grep -q '^RUN_STATUS = "NOT_DONE"' scd1_run.py || { echo "scd1_run.py guard says DONE"; exit 1; }
# gates (review finding 7): frozen files unchanged; G4 (SJD-PAC fix control) finished and not FAIL; <= 2 attempts per shard
shasum -a 256 -c FREEZE_SCD1.sha256 --quiet || { echo "frozen files changed"; exit 1; }
python3 - <<'P' || exit 1
import json, sys
g4 = json.load(open("../../sjdpac/RUN_STATUS_G4.json"))
v = g4.get("verdict", "")
if g4.get("status") != "DONE" or v.startswith("FAIL") or v.startswith("INVALID"):
    print("G4 not DONE or FAIL/INVALID:", g4.get("status"), v); sys.exit(1)
P
mkdir -p results
TAG=$MODE${SHARD:+_$SHARD}
if [ "$MODE" = gpu ] && [ "$SHARD" != diag ] && [ "$(ls results/scd1_$TAG.attempt*.log 2>/dev/null | grep -vc refused)" -ge 1 ] && [ -e results/scd1_$TAG.log ]; then
  echo "shard $SHARD already has an archived attempt and a current one: retry limit (2) reached"; exit 1
fi
if [ -e results/scd1_$TAG.log ]; then   # custody: never overwrite an earlier attempt
  n=1; while [ -e results/scd1_$TAG.attempt$n.log ]; do n=$((n+1)); done
  mv results/scd1_$TAG.log results/scd1_$TAG.attempt$n.log
  [ -e results/scd1_$TAG.json ] && mv results/scd1_$TAG.json results/scd1_$TAG.attempt$n.json
fi
date -u +%Y-%m-%dT%H:%MZ > results/scd1_$TAG.launch_utc
if [ "$MODE" = cpu ]; then
  colab run --timeout 900 scd1_run.py cpu 2>&1 | tee results/scd1_$TAG.log
else
  colab run --gpu L4 --timeout 1800 scd1_run.py gpu "$SHARD" > results/scd1_$TAG.log 2>&1; rc=$?
  echo "colab run exit $rc" >> results/scd1_$TAG.log
fi
grep '^RESULT_JSON ' results/scd1_$TAG.log | tail -1 | sed 's/^RESULT_JSON //' > results/scd1_$TAG.json
echo "saved results/scd1_$TAG.json ($(wc -c < results/scd1_$TAG.json) bytes); images: $(grep -c '^RESULT_IMG ' results/scd1_$TAG.log)"
