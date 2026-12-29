#!/usr/bin/env bash
# Does the AI upscaler make a face truer, or only sharper? A 4K video is shrunk until the face has few pixels, and
# sharpened again. Then the splats are compared with the 4K original, which none of them has seen.
#   experiments/sharper_face_check.sh VIDEO NAME [HEIGHT]
# HEIGHT is that of the shrunk video, 720 by default. For the video in experiments/results/real_person.md, the face is
# then about 90 pixels high, as in experiments/results/full_body.md. Needs the setup of real_person_video.sh and
# methods/video_upscale/setup.sh, but no HF_TOKEN. PLAIN=1 and FINER=4 add versions, see experiments/sharper_face.sh.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 1; }
work="$root/work/real/$2"; height="${3:-720}"
mkdir -p "$work"
IFS=, read -r wide high _ <<< "$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 "$1")"
# Both videos show the same part of the picture, and the small one is smaller by a whole number.
times=$((high / height)); w=$((wide / (2 * times) * 2)); h=$((high / (2 * times) * 2))
part="crop=$((w * times)):$((h * times))"
[ -f "$work/large.mp4" ] || ffmpeg -y -loglevel error -i "$1" -an -vf "$part" -c:v libx264 -crf 10 -preset fast -pix_fmt yuv420p "$work/large.mp4"
[ -f "$work/small.mp4" ] || ffmpeg -y -loglevel error -i "$1" -an -vf "$part,scale=$w:$h:flags=area" -c:v libx264 -crf 20 -pix_fmt yuv420p "$work/small.mp4"
echo "Shrunk $times times to $w x $h"
cd "$root"
VERSIONS=none experiments/real_person_video.sh "$work/small.mp4" "$2"
experiments/sharper_face.sh "$work/small.mp4" "$2" "$work/large.mp4"
