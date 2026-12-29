#!/usr/bin/env bash
# Give a splat of a real person a top and an underside, with clips that AI makes from four frames of their video.
#   experiments/real_person_orbits.sh VIDEO NAME "man in a white shirt and blue jeans"
# First runs experiments/real_person_video.sh, which finds how far the person has turned in each frame. The person must
# turn all the way around. Needs its setup, methods/multi_orbit/setup.sh and HF_TOKEN.
#
# The front, the sides and the back come from the video, everything above and below is the guess of MiniMax H3. Frames
# from more than LOWEST degrees below are left out, because the video often cuts off the legs. VERSIONS=none saves time.
# For someone who is visible down to the feet, LOWEST=-60 keeps the view from below as well.
#   clips        fitted to the AI clips alone
#   clips_video  then fitted to the whole video, which decides about all that it shows
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/methods/orbit_splat/config.sh"
[ $# -ge 3 ] || { sed -n '2,13p' "$0"; exit 1; }
video="$(realpath "$1")"; out="$root/outputs/real/$2"; work="$root/work/real/$2"
clips="$work/clips"; views="$work/clip_views"
tools="$root/work/tools-venv/bin"; fit="$WORK_DIR/fit-venv/bin"
cd "$root"
run() { env PATH="$tools:$PATH" python "$@"; }
[ -f "$out/video.json" ] || experiments/real_person_video.sh "$video" "$2"

[ -f "$work/four/270.png" ] || run tools/turned_pictures.py "$out/video.json" "$work/turn" "$work/four"
if [ ! -f "$clips/frames.json" ]; then
  methods/orbit_splat/with_comfyui.sh "$out/comfyui-clips.log" "$tools/python" methods/multi_orbit/make_clips.py "$clips" \
    --pictures "$work/four/000.png" "$work/four/090.png" "$work/four/180.png" "$work/four/270.png" --subject "$3" \
    --prompt "$WORK_DIR/prompts/orbit_3ref_caption.txt" --comfyui "$COMFYUI" --server "http://127.0.0.1:$PORT" \
    --seed "${SEED:-20260926}" --lowest "${LOWEST:--30}"
fi
[ -d "$clips/masks" ] || env PATH="$fit:$PATH" python methods/orbit_splat/cut_out.py "$clips"
if [ ! -f "$views/all_clips" ]; then
  height="$(cat "$work/four/height.txt")"
  if ! env PATH="$fit:$PATH" python methods/multi_orbit/find_cameras.py "$clips" "$views" --height "$height"; then
    # Plain clothes give COLMAP little to hold on to. The orbit alone is easier, and the others follow from it.
    env PATH="$fit:$PATH" python methods/multi_orbit/find_cameras.py "$clips" "$views" --height "$height" --only orbit
    run tools/fit_clips.py "$views" "$out/clips_orbit.ply" --only orbit --correct
    run methods/multi_orbit/place_clips.py "$clips" "$views" "$out/clips_orbit.ply"
  fi
  touch "$views/all_clips"
fi
[ -f "$out/clips_raw.ply" ] || run tools/fit_clips.py "$views" "$out/clips_raw.ply"
# Onto the four real frames, so that the cameras and movements that were found before also hold for this splat.
[ -f "$out/clips.ply" ] || run tools/align_splat.py "$out/clips_raw.ply" "$work/four" "$out/clips.ply" --colours | tee "$out/clips_aligned.txt"
[ -f "$out/clips_video.ply" ] || run tools/fit_video.py "$out/clips.ply" "$work/turn" "$work/camera.json" "$out/clips_video.ply" --sharp-start --sharp-below "${LOWEST:-0}"

# Each pair of splats is scored with its own movements, on the same frames that no fit has used.
{
  cat "$views/cameras.md" "$out/clips_raw.md"
  printf '\nFrom the clips\n\n'
  run tools/score_video.py "$out/clips_video.json" "$work/turn" "$out/clips_frames.jpg" clips="$out/clips.ply" clips_video="$out/clips_video.ply"
  printf '\nWithout the clips\n\n'
  run tools/score_video.py "$out/video.json" "$work/turn" "$out/video_frames.jpg" splat="$out/splat.ply" video="$out/video.ply"
} | tee "$out/clips_scores.md"
