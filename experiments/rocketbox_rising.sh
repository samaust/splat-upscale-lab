#!/usr/bin/env bash
# Does a video with a rising camera give a better splat than one with a fixed camera? With a made-up video.
#   experiments/rocketbox_rising.sh [CHARACTER]
# Needs experiments/rocketbox.sh, for the low-resolution start splat.
#
# The character turns around twice in 20 seconds, once for a fixed camera (level) and once for a hand-held one that
# goes up by 55 degrees and comes nearer (rising). Both give 100 frames. The splats are scored on the same pictures,
# which belong to neither video: from all sides, and 0, 20, 40 and 60 degrees above the first camera.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="${1:-Male_Adult_13}"
films="$root/work/rocketbox-rising/$name"; out="$root/outputs/rocketbox/$name"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
[ -f "$out/low.ply" ] || { echo "Run experiments/rocketbox.sh $name first" >&2; exit 1; }

film() {
  [ -f "$films/$1/truth.json" ] || "$root/work/blender-venv/bin/python" data/rocketbox/turning.py \
    "$root/work/rocketbox/Assets/Avatars/Adults/$name" "$films/$1" --threads "${THREADS:-8}" "${@:2}"
}
film level --turns 2 --seconds 20 --every 5
film rising --turns 2 --seconds 20 --every 5 --rise 55
film check --check

[ -f "$out/level.ply" ] || python tools/fit_video.py "$out/low.ply" "$films/level" "$films/level/camera.json" "$out/level.ply"
[ -f "$out/rising.ply" ] || python tools/fit_video.py "$out/low.ply" "$films/rising" "$films/rising/camera.json" "$out/rising.ply" --moving-camera

{
  for video in level rising; do
    printf '\n%s: how well the movements were found\n\n' "$video"
    python experiments/turning_accuracy.py "$films/$video/truth.json" "$out/$video.json"
  done
  printf '\nPictures from all sides, "above" from 40 and 60 degrees\n\n'
  python tools/score_video.py "$out/rising.json" "$films/check" "$out/rising.jpg" low="$out/low.ply" level="$out/level.ply" rising="$out/rising.ply"
} | tee "$out/rising.md"
