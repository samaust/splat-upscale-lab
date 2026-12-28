#!/usr/bin/env bash
# Fit a splat of a real person to a whole video in which they turn around.
#   experiments/real_person_video.sh VIDEO NAME
# First runs experiments/real_person.sh, with its setup, for a start splat, the camera and a version to compare with.
# VERSIONS=none leaves out that version.
# KEEP lists the frames that are only for scoring. The default suits the video in experiments/results/real_person.md.
# MOVING=1 is for a camera that moves, for example from the height of the face to above the head. The person may then
# also turn more than once. The first frame must still show the front.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/methods/orbit_splat/config.sh"
[ $# -ge 2 ] || { sed -n '2,5p' "$0"; exit 1; }
video="$(realpath "$1")"; out="$root/outputs/real/$2"; work="$root/work/real/$2"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
VERSIONS="${VERSIONS:-eight_upscaled}" experiments/real_person.sh "$video" "$2"

first="$(python -c "import json, sys; print(json.load(open(sys.argv[1]))[0]['frame'])" "$work/shots/frames.json")"
[ -f "$work/turn/frames.json" ] || python tools/video_frames.py "$video" "$work/turn" --first "$first" \
  --keep ${KEEP:-54 64 100 125 150 175 200 225 258 266 282}
[ -d "$work/turn/masks" ] || env PATH="$WORK_DIR/fit-venv/bin:$PATH" python methods/orbit_splat/cut_out.py "$work/turn"
# The front photo is the first frame, and its camera is known relative to the start splat.
python - "$out/used/transforms_photos.json" "$work/camera.json" <<'PY'
import json, sys
source = json.load(open(sys.argv[1]))["frames"][0]["source"]
json.dump({k: source[k] for k in ("rotation", "shift", "focal", "size")}, open(sys.argv[2], "w"))
PY
[ -f "$out/video.ply" ] || python tools/fit_video.py "$out/splat.ply" "$work/turn" "$work/camera.json" "$out/video.ply" ${MOVING:+--moving-camera}

splats=(splat="$out/splat.ply")
[ ! -f "$out/eight_upscaled.ply" ] || splats+=(eight="$out/eight_upscaled.ply")
splats+=(video="$out/video.ply")
python tools/score_photos.py "$out/kept" "$out/video_photos.jpg" --same "$out/used" "${splats[@]}" | tee "$out/video_scores.md"
python tools/score_video.py "$out/video.json" "$work/turn" "$out/video_frames.jpg" "${splats[@]}" | tee -a "$out/video_scores.md"
