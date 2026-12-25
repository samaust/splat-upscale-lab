#!/usr/bin/env bash
# How many real close-ups does it take to bring back a face?  experiments/rocketbox_closeups.sh [CHARACTER]
# Needs experiments/rocketbox.sh. Also starts from the SeedVR2 result if experiments/rocketbox_video.sh has run.
#
# Each run refits a splat to 1, 3 or 8 true close-ups of the head, while it must still match the
# low-resolution film of the whole body. `moved` runs put the cameras 1 degree and 1 cm off, as
# positions estimated from real photos would be; `corrected` lets the refit fix them. `slow` runs
# change shapes 10 times more slowly than colours, which stops a single photo from bending the head.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="${1:-Male_Adult_13}"
other="${OTHER:-Male_Adult_02}"
head="${HEAD_CENTER:-0 -0.05 1.65}"
data="$root/work/rocketbox-renders/$name"
out="$root/outputs/rocketbox/$name"
photos="$out/closeups"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
mkdir -p "$photos"
[ -f "$out/anchorsplat_20x.ply" ] || { echo "Run experiments/rocketbox.sh $name first" >&2; exit 1; }
[ -f "$out/video/body/video.mkv" ] || python tools/orbit_frames.py "$out/low.ply" "$out/video/body"

refit() {  # NAME START COUNT [more options]
  local target="$photos/$1.ply" start="$2" count="$3"; shift 3
  [ -f "$target" ] || python tools/refine_splat.py "$start" "$target" "$out/video/body" --steps "${STEPS:-4000}" \
    --photos "$data/closeup" --photo-count "$count" --only-near $head 0.18 "$@"
}

splats=(anchorsplat="$out/anchorsplat_20x.ply")
for count in 1 3 8; do
  refit "anchor_$count" "$out/anchorsplat_20x.ply" "$count"
  splats+=("anchor_$count=$photos/anchor_$count.ply")
done
if [ -f "$out/video_ai_stage1.ply" ]; then
  splats+=(ai="$out/video_ai_stage1.ply")
  for count in 1 3 8; do
    refit "ai_$count" "$out/video_ai_stage1.ply" "$count"
    splats+=("ai_$count=$photos/ai_$count.ply")
  done
fi
for count in 1 3; do
  refit "anchor_${count}_slow" "$out/anchorsplat_20x.ply" "$count" --shape-rate 0.1
  splats+=("anchor_${count}_slow=$photos/anchor_${count}_slow.ply")
done
refit anchor_3_moved "$out/anchorsplat_20x.ply" 3 --camera-error 1 1
refit anchor_3_corrected "$out/anchorsplat_20x.ply" 3 --camera-error 1 1 --correct-cameras
splats+=(anchor_3_moved="$photos/anchor_3_moved.ply" anchor_3_corrected="$photos/anchor_3_corrected.ply" ceiling="$out/ceiling.ply")

python tools/compare_splats.py "$data" "$photos/comparison" "${splats[@]}"
extra=()
[ -f "$root/work/rocketbox-renders/$other/transforms_face.json" ] && extra=(--other "$root/work/rocketbox-renders/$other")
python tools/likeness.py "$data" "${extra[@]}" "${splats[@]}" | tee "$photos/comparison/likeness.md"
