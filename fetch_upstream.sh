#!/usr/bin/env bash
# Fetch the third-party sampler files this audit runs, at the pinned commits in upstream.tsv, and check each
# sha256. Nothing upstream is redistributed in this repository; the Tier 0 harnesses read these files from the
# paths in the `dest` column. Needs curl and network access to raw.githubusercontent.com.
set -euo pipefail
cd "$(dirname "$0")"
tail -n +2 upstream.tsv | while IFS=$'\t' read -r repo commit path lines dest sha; do
  mkdir -p "$(dirname "$dest")"
  tmp="$dest.part"
  curl -fsSL "https://raw.githubusercontent.com/$repo/$commit/$path" -o "$tmp"
  if [ "$lines" != "-" ]; then sed -n "${lines/-/,}p" "$tmp" > "$tmp.cut" && mv "$tmp.cut" "$tmp"; fi
  got=$(shasum -a 256 "$tmp" 2>/dev/null | cut -d' ' -f1 || sha256sum "$tmp" | cut -d' ' -f1)
  if [ "$got" != "$sha" ]; then echo "HASH MISMATCH $repo@$commit $path: $got" >&2; rm -f "$tmp"; exit 1; fi
  mv "$tmp" "$dest"; echo "ok  $dest"
done
