#!/usr/bin/env bash
# reproduce.sh must fail on tampered records. Two cases, each on a fresh copy with its checksum refreshed so that
# only the re-derived analysis can catch it: (a) one G4 image record's row index changed, (b) one G3 image record
# deleted. Each must make reproduce.sh exit non-zero with MISMATCH; the untouched copy must pass first.
set -uo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
git ls-files >/dev/null 2>&1 || true
run() {  # name python-snippet
  rm -rf "$T/repo"; mkdir "$T/repo"; tar --exclude=./.git -cf - . | (cd "$T/repo" && tar -xf -)
  (cd "$T/repo" && python3 -c "$2" && python3 - <<'PYEOF'
import hashlib, re, sys
s = open("SHA256SUMS").read()
for line in s.splitlines():
    h, p = line.split("  ", 1)
    if p.endswith(".log"):
        n = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if n != h:
            s = s.replace(line, f"{n}  {p}")
open("SHA256SUMS", "w").write(s)
PYEOF
  )
  if (cd "$T/repo" && ./reproduce.sh) > "$T/out.txt" 2>&1; then echo "NEGATIVE CONTROL FAILED ($1): reproduce.sh passed"; exit 1; fi
  grep -q MISMATCH "$T/out.txt" || { cat "$T/out.txt"; echo "NEGATIVE CONTROL FAILED ($1): no MISMATCH"; exit 1; }
  echo "ok  $1 caught"
}
./reproduce.sh > "$T/base.txt" 2>&1 || { cat "$T/base.txt"; echo "baseline failed"; exit 1; }
run "G4 row index changed" '
import json
p = "sjdpac/results/g4_gpu_a.log"; L = open(p).read().split("\n")
i = next(k for k, l in enumerate(L) if l.startswith("RESULT_IMG "))
r = json.loads(L[i][11:]); r["row"] += 1; L[i] = "RESULT_IMG " + json.dumps(r); open(p, "w").write("\n".join(L))'
run "G3 image record deleted" '
p = "sjdpac/results/g3_gpu_c.log"; L = open(p).read().split("\n")
i = next(k for k, l in enumerate(L) if l.startswith("RESULT_IMG ")); del L[i]; open(p, "w").write("\n".join(L))'
echo "negative control ok"
