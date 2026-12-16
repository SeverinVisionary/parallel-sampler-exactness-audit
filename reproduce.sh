#!/usr/bin/env bash
# Check every shipped record and re-derive every Tier 1 analysis from the shipped run logs.
# Exit status 0 means all checks passed; any mismatch exits non-zero.
#   ./reproduce.sh            checksums + the nine Tier 1 analyses (about a minute; Python 3 with numpy)
#   ./reproduce.sh --upstream also fetch the pinned upstream files and check their hashes (network)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" -c "import numpy, sys; sys.exit(int(numpy.__version__.split('.')[0]) < 2)" || {
  echo "needs numpy >= 2 for $PY (the expected outputs print numpy 2 scalar reprs)" >&2; exit 2; }
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

echo "== checksums"
if command -v sha256sum >/dev/null; then sha256sum -c --quiet SHA256SUMS; else shasum -a 256 -c --quiet SHA256SUMS; fi

echo "== Tier 1 analyses, re-derived from the run logs"
check() {  # dir expected-file analyzer args...
  local d=$1 exp=$2; shift 2
  (cd "$d" && "$PY" "$@") > "$TMP/out.txt" 2>&1
  if cmp -s "$TMP/out.txt" "$d/$exp"; then echo "ok  $d/$exp"; else echo "MISMATCH $d/$exp" >&2; diff "$TMP/out.txt" "$d/$exp" | head -5 >&2; exit 1; fi
}
check sjdpac results/g1_look1_analysis.txt analyze_g1.py 1 results/g1_gpu_a.log results/g1_gpu_b.log
check sjdpac results/g2_look1_analysis.txt analyze_g2.py 1 results/g2_gpu_1.log
check sjdpac results/g2_look1_invalid_analysis.txt analyze_g2.py 1 results/g2_gpu_1_invalid.log
check sjdpac results/g2_look2_analysis.txt analyze_g2.py 2 results/g2_gpu_1.log results/g2_gpu_2.log
check sjdpac results/g3_analysis.txt analyze_g3.py results/g3_gpu_a.log results/g3_gpu_b.log results/g3_gpu_c.log results/g3_gpu_d.log
check sjdpac results/g4_analysis.txt analyze_g4.py results/g4_gpu_a.log results/g4_gpu_b.log results/g4_gpu_c.log
check exactness_audit/scd1 results/scd1_analysis.txt analyze_scd1.py results/scd1_gpu_a.log results/scd1_gpu_b.log results/scd1_gpu_f.log
check exactness_audit/scd1 results/scd1_analysis_INVALID_a_fail1.txt analyze_scd1.py results/scd1_gpu_a.attempt1.log results/scd1_gpu_b.log results/scd1_gpu_f.log
check exactness_audit/pure1 results/pure1_analysis.txt analyze_pure1.py results/pure1_gpu_s.log

for a in "$@"; do
  case $a in
    --upstream) ./fetch_upstream.sh ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done
echo "ALL CHECKS PASSED"
