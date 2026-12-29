#!/usr/bin/env bash
# Make a splat of a real person from one frame of a video, and sharpen its face with other frames.
#   experiments/real_person.sh VIDEO NAME
# The person must turn slowly in front of a fixed camera, at least 45 degrees to both sides.
# Needs methods/orbit_splat/setup.sh, methods/anchorsplat/setup.sh and, for one photo, methods/side_views/setup.sh.
#
# Photos 0 to 2 (front and both sides) are used, and 8 to 12 as well for the version with eight photos.
# Photos 3 to 7, from other moments, are only for scoring. VERSIONS="eight_upscaled" makes only some versions, and
# VERSIONS=none only the splat from the orbit, without AnchorSplat.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/methods/orbit_splat/config.sh"
[ $# -ge 2 ] || { sed -n '2,11p' "$0"; exit 1; }
video="$(realpath "$1")"; out="$root/outputs/real/$2"; shots="$root/work/real/$2/shots"
tools="$root/work/tools-venv/bin"; fit="$WORK_DIR/fit-venv/bin"
max_error="${MAX_ERROR:-0.03}"  # looser than usual: the orbit model invents the sides of the face
cd "$root"
mkdir -p "$out" "$shots"

run() { env PATH="$tools:$PATH" python "$@"; }
[ -f "$shots/frames.json" ] || run tools/pick_frames.py "$video" "$shots" --turns ${TURNS:-0 -40 40 -20 20 0 -32 32 -13 13 -26 -50 50}
used=("$shots/photo_0.png" "$shots/photo_1.png" "$shots/photo_2.png")
kept=("$shots"/photo_[3-7].png)
more=("$shots"/photo_{8,9,10,11,12}.png)

if [ ! -f "$out/fit/gaussians.ply" ]; then
  frame="$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))[0]['frame'])" "$shots/frames.json")"
  (cd "$SRC_DIR" && PATH="$fit:$PATH" python orbit/first_frame.py --input "$video" --start_frame "$frame" --lora pablodawson --output "$out/orbit")
  if [ ! -f "$out/orbit/frames/072.png" ]; then
    methods/orbit_splat/with_comfyui.sh "$out/comfyui.log" python3 methods/orbit_splat/make_orbit.py \
      "$out/orbit/orbit.png" "$out/orbit/pablodawson.txt" "$out/orbit/frames" \
      --comfyui "$COMFYUI" --server "http://127.0.0.1:$PORT" --seed "${SEED:-0}"
  fi
  (cd "$SRC_DIR" && PATH="$fit:$PATH" python orbit/fit_splat.py --orbit "$out/orbit/frames" --photo "$out/orbit/photo.png" --output "$out/fit")
fi
[ -f "$out/splat.ply" ] || run tools/turn_splat.py "$out/fit/gaussians.ply" "$out/splat.ply" --up y --face-height 0.19

# The same cameras for every splat: they are found on the first one. One camera filmed everything, so the zoom found
# from the photos that are used also holds for the others.
if [ ! -f "$out/used/transforms_photos.json" ]; then
  run tools/locate_photos.py "$out/splat.ply" "$out/used" "${used[@]}" --same-zoom --max-error "$max_error" | tee "$out/placement.txt"
fi
fov="$(sed -n 's/.*--fov //p' "$out/placement.txt")"
[ -f "$out/kept/transforms_photos.json" ] || run tools/locate_photos.py "$out/splat.ply" "$out/kept" "${kept[@]}" --fov "$fov" --max-error 0.05 |
  tee -a "$out/placement.txt"

splats=(splat="$out/splat.ply")
versions="${VERSIONS:-three three_upscaled three_corrected eight_upscaled one_upscaled}"
if [[ "$versions" == *_* ]]; then
  [ -f "$out/anchorsplat.ply" ] || methods/anchorsplat/upscale.sh "$out/splat.ply" "$out/anchorsplat.ply" 20x
  splats+=(anchorsplat="$out/anchorsplat.ply")
fi
sharpen() {  # NAME START [options]
  [[ " $versions " == *" $1 "* ]] || return 0
  local target="$out/$1.ply" start="$out/$2.ply"; shift 2
  [ -f "$target" ] || run tools/sharpen_face.py "$start" "$target" --original "$out/splat.ply" --fov "$fov" --max-error "$max_error" "$@"
  splats+=("$(basename "$target" .ply)=$target")
}
sharpen three splat --photos "${used[@]}"
sharpen three_upscaled anchorsplat --photos "${used[@]}"
sharpen three_corrected anchorsplat --photos "${used[@]}" --correct-cameras
MAX=$max_error; max_error=0.05  # turned further, so they match the invented sides worse
sharpen eight_upscaled anchorsplat --photos "${used[@]}" "${more[@]}"
max_error=$MAX
if [ -x "$root/work/side_views/venv/bin/python" ]; then
  sharpen one_upscaled anchorsplat --photos "${used[0]}"
fi
# Only for VERSIONS that name them: see experiments/real_person_one_photo.sh.
sharpen one_photo anchorsplat --photos "${used[0]}" --side-views real
sharpen one_edgar anchorsplat --photos "${used[0]}" --model edgar
sharpen one_edgar_direct splat --photos "${used[0]}" --model edgar
sharpen one_both anchorsplat --photos "${used[0]}" --model edgar --views-from "$out/one_upscaled.ply"
sharpen three_edgar anchorsplat --photos "${used[@]}" --side-views ai --model edgar --views-from "$out/three_upscaled.ply"
run tools/score_photos.py "$out/kept" "$out/comparison.jpg" --same "$out/used" "${splats[@]}" | tee "$out/scores.md"
