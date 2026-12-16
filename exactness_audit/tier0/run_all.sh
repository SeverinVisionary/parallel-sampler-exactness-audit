#!/usr/bin/env bash
# Reproduce every Tier 0 row of the audit table (CPU; torch 2.5.1, transformers 4.47.1 in a venv).
# Each script asserts the sha256 of the pinned evidence copies it executes verbatim.
# usage: PY=/path/to/venv/python ./run_all.sh OUTDIR     (runs serially; ~1-2 CPU-hours in all)
set -euo pipefail
PY=${PY:-python}; OUT=${1:-repro}; mkdir -p "$OUT"; cd "$(dirname "$0")"
r() { echo "+ $*" >&2; "$PY" "$@"; }
# SJD @b389cfb2: exact at T=1 (t1), not exact at T=0.7 (t07)
for s in 0 1; do r tier0_sjd.py t1 100000 $s; done > "$OUT/sjd.jsonl"
r tier0_sjd.py t07 100000 0 >> "$OUT/sjd.jsonl"
# SCD-MC @7322379d: code not exact; sjd (break restored) and fix (L293) exact
for a in code sjd fix; do r tier0_scdmc.py $a 200000; done > "$OUT/scdmc.jsonl"
# SCD-GS @7322379d: exact
r tier0_scdgs.py code 200000 > "$OUT/scdgs.jsonl"
# PURE @2c6ae901: static10 null, static09 = SJD's T != 1 defect, pure10 = slab top-k (K), pure09 = shipped;
# sfix09 / fix09 = fixes
for c in 1 0; do for a in static10 static09 pure10 pure09 sfix09 fix09; do r tier0_pure.py $a $c 20000 0; done; done > "$OUT/pure.jsonl"
# Lumina-mGPT-2.0 @0a54b9e0: residual fallback to p (F); fix arm exact
for row in broad sharp; do for c in rnd near far; do r tier0_lmg2.py $c code $row 20000 0; r tier0_lmg2.py $c fix $row 0 0; done; done > "$OUT/lmg2.jsonl"
# SJD-PAC @4fbc099: authors' sampler on synthetic trees (defect 1) and the gated port
r ../../sjdpac/sjd_original_check.py 200000 > "$OUT/sjdpac_original_check.txt"
$PY tier0_pure_mfix.py > "$OUT/tier0_pure_mfix.log" 2>&1   # PURE M fix: support check
$PY tier0_scdmc_janus.py code 200000 > "$OUT/tier0_scdmc_janus.jsonl"; $PY tier0_scdmc_janus.py fix 200000 >> "$OUT/tier0_scdmc_janus.jsonl"
for c in "mc none 200000 4 4 4 0" "mc 0.8 200000 4 4 4 0" "nomc none 200000 4 4 4 0" "l293 none 200000 4 4 4 0" "mc none 200000 4 4 4 1" "mc 0.8 200000 4 4 4 1" "nomc 0.8 200000 4 4 4 0" "l293 0.8 200000 4 4 4 0"; do $PY tier0_cosmos.py $c; done > "$OUT/tier0_cosmos.jsonl"
$PY tier0_simplear.py 100000 > "$OUT/tier0_simplear.jsonl"
echo "done: $OUT" >&2
