#!/usr/bin/env bash
# Download the SurgPose sequence zips from Zenodo (open access, CC BY 4.0, no account needed)
# and verify them against the SHA-256 list recorded in data_manifest/surgpose_sha256.txt.
#
#   scripts/download_surgpose.sh [DEST_DIR] [SEQ ...]      (default: data/zips, all 34 sequences)
#
# Record: https://zenodo.org/records/15278516   DOI: 10.5281/zenodo.15278516
# Downloads run one at a time: Zenodo returns HTTP 403 to bursts of parallel requests.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dest="${1:-$here/data/zips}"
shift || true
mkdir -p "$dest"
manifest="$here/data_manifest/surgpose_sha256.txt"
if [ "$#" -gt 0 ]; then seqs=("$@"); else mapfile -t seqs < <(awk '{print $2}' "$manifest" | sed 's/\.zip$//'); fi
for s in "${seqs[@]}"; do
  f="$s.zip"
  want="$(awk -v f="$f" '$2==f {print $1}' "$manifest")"
  if [ -f "$dest/$f" ] && [ "$(sha256sum "$dest/$f" | cut -d' ' -f1)" = "$want" ]; then
    echo "ok (cached) $f"; continue
  fi
  for attempt in 1 2 3 4; do
    curl -fL --retry 5 -C - "https://zenodo.org/records/15278516/files/$f?download=1" -o "$dest/$f" && break || true
    echo "retry $f in 120 s (attempt $attempt)"; sleep 120
  done
  got="$(sha256sum "$dest/$f" | cut -d' ' -f1)"
  if [ "$got" != "$want" ]; then echo "CHECKSUM MISMATCH $f" >&2; exit 1; fi
  echo "ok $f"
done
