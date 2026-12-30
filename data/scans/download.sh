#!/usr/bin/env bash
# Download scans of real people from HSRD-100 to work/scans:  data/scans/download.sh NAME...   (names in people.json)
# LEVEL=LOD0 has 1 million triangles and a 16K texture, 120 to 350 MB each. LOD1 has 100,000 and 8K, for tests.
set -euo pipefail
[ $# -gt 0 ] || { sed -n '2,3p' "$0"; exit 1; }
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
from="https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/30afa4d7d40a2096bd9394c1d62a27002928a381/data"
for name in "$@"; do
  folder="$root/work/scans/$name"
  [ ! -d "$folder" ] || continue
  rm -rf "$folder.partial" && mkdir -p "$folder.partial"
  curl -fsSL --retry 3 -o "$folder.partial/scan.zip" "$from/${name%%-*}/$name/scans/$name-Scan-${LEVEL:-LOD0}.zip"
  python3 -m zipfile -e "$folder.partial/scan.zip" "$folder.partial"
  rm "$folder.partial/scan.zip"
  mv "$folder.partial" "$folder"
done
