#!/usr/bin/env bash
# Sharpen a face from ordinary photos with unknown cameras.  experiments/rocketbox_snapshots.sh [CHARACTER]
# Needs experiments/rocketbox.sh and, for the single photo, methods/side_views/setup.sh.
#
# `known` uses close-ups with their true cameras, for comparison. `three` uses three snapshots, `corrected`
# also lets the refit adjust their cameras, and `one` uses the front snapshot with AI side views.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="${1:-Male_Adult_13}"
data="$root/work/rocketbox-renders/$name"
shots="$root/work/rocketbox-snapshots/$name"
out="$root/outputs/rocketbox/$name"
work="$out/snapshots"
start="$out/anchorsplat_20x.ply"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
mkdir -p "$work"
[ -f "$start" ] || { echo "Run experiments/rocketbox.sh $name first" >&2; exit 1; }
if [ ! -f "$shots/photo_5.jpg" ]; then
  "$root/work/blender-venv/bin/python" data/rocketbox/snapshots.py "$root/work/rocketbox/Assets/Avatars/Adults/$name" "$shots"
  python data/rocketbox/snapshots.py --finish "$shots"
fi

[ -f "$work/all/transforms_photos.json" ] || python tools/locate_photos.py "$start" "$work/all" "$shots"/photo_?.jpg
python experiments/camera_accuracy.py "$shots/truth.json" "$work/all/transforms_photos.json" | tee "$work/cameras.md"

sharpen() {  # NAME [options]
  local target="$work/$1.ply"; shift
  [ -f "$target" ] || python tools/sharpen_face.py "$start" "$target" --original "$out/low.ply" "$@"
}
three=("$shots/photo_0.jpg" "$shots/photo_1.jpg" "$shots/photo_2.jpg")
sharpen known --photos "$data/closeup" --use 0 1 2
sharpen three --photos "${three[@]}"
sharpen corrected --photos "${three[@]}" --correct-cameras
splats=(anchorsplat="$start" known="$work/known.ply" three="$work/three.ply" corrected="$work/corrected.ply")
if [ -x "$root/work/side_views/venv/bin/python" ]; then
  sharpen one --photos "$shots/photo_0.jpg"
  splats+=(one="$work/one.ply")
fi
python tools/compare_splats.py "$data" "$work/comparison" "${splats[@]}"
python tools/likeness.py "$data" "${splats[@]}" | tee "$work/comparison/likeness.md"
