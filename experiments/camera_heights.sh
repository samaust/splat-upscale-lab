#!/usr/bin/env bash
# How much does it help to film a person from more than one height?  experiments/camera_heights.sh [PERSON]
# Needs tools/setup.sh and "methods/orbit_splat/setup.sh fit" (for the outlines), and 30 GB of disk.
#
# The same real head is fitted from a single ring of cameras, from two rings, from as many cameras at all heights,
# and from all cameras. Two more fits have only as many cameras as the single ring. Each result is scored on cameras
# that were kept out, from below, level, high and the top. Takes about 40 minutes on an A40.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/methods/orbit_splat/config.sh"
person="${1:-002645310}"; data="$root/work/multiface/$person/test-set"; out="$root/outputs/multiface/$person"
steps="${STEPS:-15000}"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
mkdir -p "$out"
[ -f "work/multiface/$person/recording.txt" ] || data/multiface/download.sh "$person"
recording="$(cat "work/multiface/$person/recording.txt")"
[ -f "$data/frames.json" ] || python data/multiface/prepare.py pictures "$recording" "$data"
[ -d "$data/masks" ] || env PATH="$WORK_DIR/fit-venv/bin:$PATH" python methods/orbit_splat/cut_out.py "$data"
[ -f "$data/transforms_all.json" ] || python data/multiface/prepare.py views "$recording" "$data" | tee "$out/sets.txt"

splats=()
for name in one two-few spread-few two spread all; do
  [ -f "$out/$name.ply" ] || python tools/fit_splat.py "$data" "$out/$name.ply" --set "$name" --steps "$steps" --points 30000
  splats+=("$name=$out/$name.ply")
done
python tools/compare_splats.py "$data" "$out/comparison" "${splats[@]}" --sets low level high top | tee "$out/scores.md"
# The same for the head alone: a circle of 10 cm around its middle, without the shoulders and clothes.
python tools/compare_splats.py "$data" "$out/comparison-head" "${splats[@]}" --sets low level high top --middle 0.6 \
  | tee "$out/scores-head.md"
