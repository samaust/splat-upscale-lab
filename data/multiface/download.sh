#!/usr/bin/env bash
# Download the neutral face of one person from Multiface, 9 GB.  data/multiface/download.sh [PERSON] [EXPRESSION]
# Persons 002421669, 002645310 and 5067077 were filmed by about 147 cameras, the others by about 40.
# Only 002645310 has the short EXP_neutral_peak in one file.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
person="${1:-002645310}"; expression="${2:-EXP_neutral_peak}"
out="$root/work/multiface/$person"
base="https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/MugsyDataRelease/v0.0/identities/$person"
mkdir -p "$out"
cd "$out"
curl -fsSL -o CHECKSUM "$base/CHECKSUM"
for name in metadata.tar "images--$expression.tar"; do
  [ -f "$name.done" ] && continue
  curl -fL --retry 5 -C - -sS -o "$name" "$base/$name"
  sum="$(awk -v n="$name" '{f = $NF; sub(/.*\//, "", f); if (f == n) print $1}' CHECKSUM)"
  [ "$(md5sum "$name" | cut -d' ' -f1)" = "$sum" ] || { echo "$name is damaged" >&2; exit 1; }
  tar --no-same-owner -xf "$name"
  rm "$name"
  touch "$name.done"
done
# The archives hold a folder like m--DATE--0000--PERSON--GHS, or its contents.
krt="$(find . -name KRT | head -1)"
[ -n "$krt" ] || { echo "No cameras (KRT) in the download" >&2; exit 1; }
echo "$out/$(dirname "$krt")" > recording.txt
[ -d "$(dirname "$krt")/images" ] || mv "$(find . -type d -name images | head -1)" "$(dirname "$krt")/"
cat recording.txt
