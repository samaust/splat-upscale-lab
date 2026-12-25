#!/usr/bin/env bash
# Can AI-sharpened side views stand in for real ones?  experiments/rocketbox_single_photo.sh [CHARACTER]
# Needs experiments/rocketbox.sh, tools/setup.sh and methods/side_views/setup.sh.
#
# Only the front photo is real. The side views are taken from exactly where the 2nd and 3rd real close-ups
# are, so the result can be compared with a refit to three real photos (`real`).
# Optional: MODELS="qwen klein", STARTS="1 0.9" (see sharpen.py), SEEDS=2, STEPS=4000 for each refit.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="${1:-Male_Adult_13}"
other="${OTHER:-Male_Adult_02}"
head="${HEAD_CENTER:-0 -0.05 1.65}"
data="$root/work/rocketbox-renders/$name"
out="$root/outputs/rocketbox/$name"
work="$out/single_photo"
start="$out/anchorsplat_20x.ply"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
mkdir -p "$work"
[ -f "$start" ] || { echo "Run experiments/rocketbox.sh $name first" >&2; exit 1; }
[ -f "$out/video/body/video.mkv" ] || python tools/orbit_frames.py "$out/low.ply" "$out/video/body"

refit() {  # NAME PHOTOS COUNT
  [ -f "$work/$1.ply" ] || python tools/refine_splat.py "$start" "$work/$1.ply" "$out/video/body" \
    --steps "${STEPS:-4000}" --photos "$2" --photo-count "$3" --only-near $head 0.18 --shape-rate 0.1
}

refit front "$data/closeup" 1
refit real "$data/closeup" 3
splats=(anchorsplat="$start" front="$work/front.ply")
views="$work/views"
# From the front photo (10 degrees, -2 up) to the real side photos (-45, 5 up) and (45, 12 up).
[ -f "$views/transforms_frames.json" ] ||
  python tools/side_views.py "$start" "$data/closeup" "$views" --turn -55 7 --turn 35 14
for model in ${MODELS:-qwen}; do
  for strength in ${STARTS:-1}; do
    run="$work/${model}_$strength"
    [ -f "$run/sharpened/done" ] || {
      "$root/work/side_views/venv/bin/python" methods/side_views/sharpen.py "$views" "$data/closeup/000.png" \
        "$run/sharpened" --model "$model" --start "$strength" --seeds "${SEEDS:-2}"
      touch "$run/sharpened/done"
    }
    echo "$model, start $strength"
    python tools/pick_views.py "$views" "$run/sharpened" "$data/closeup" "$run" --truth 1 2
    refit "${model}_$strength" "$run/photos" 3
    splats+=("${model}_$strength=$work/${model}_$strength.ply")
  done
done
splats+=(real="$work/real.ply")

python tools/compare_splats.py "$data" "$work/comparison" "${splats[@]}"
extra=()
[ -f "$root/work/rocketbox-renders/$other/transforms_face.json" ] && extra=(--other "$root/work/rocketbox-renders/$other")
python tools/likeness.py "$data" "${extra[@]}" "${splats[@]}" | tee "$work/comparison/likeness.md"
