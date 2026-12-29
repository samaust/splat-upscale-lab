#!/usr/bin/env bash
# The ways to sharpen a face from the README, on a real person from a video.
#   experiments/real_person_one_photo.sh VIDEO NAME
# Everything is made from one front frame: the splat, and the photo that sharpens it. Only `three_upscaled` and
# `three_edgar` see two more. The rest of the video is the truth, also for the sides and the back. Its movements are found by fitting a splat
# to the whole video, which is the best that this video can give (`video`).
# Needs the setup of real_person.sh, methods/side_views/setup.sh and methods/edgar/setup.sh. KEEP is the same as in
# real_person_video.sh.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 1; }
out="$root/outputs/real/$2"; work="$root/work/real/$2"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
export VERSIONS="one_photo one_edgar one_edgar_direct one_upscaled one_both three_upscaled three_edgar"
experiments/real_person_video.sh "$1" "$2"
splats=(splat="$out/splat.ply" anchorsplat="$out/anchorsplat.ply")
for name in $VERSIONS; do splats+=("$name=$out/$name.ply"); done
splats+=(video="$out/video.ply")
python tools/score_photos.py "$out/kept" "$out/one_photo_photos.jpg" --same "$out/used" "${splats[@]}" | tee "$out/one_photo_scores.md"
python tools/score_video.py "$out/video.json" "$work/turn" "$out/one_photo_frames.jpg" "${splats[@]}" | tee -a "$out/one_photo_scores.md"
