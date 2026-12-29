#!/usr/bin/env bash
# Repeat the last fit to a video with heads that an AI upscaler has enlarged, and see if the face gets better.
#   experiments/sharper_face.sh VIDEO NAME [LARGE_VIDEO]
# First run experiments/real_person_video.sh or real_person_orbits.sh with the same VIDEO and NAME. Also needs
# methods/video_upscale/setup.sh. With PLAIN=1 it also makes a version that is enlarged without AI. With FINER=4 it
# also makes versions that are drawn 4 times finer than the video while fitting, without AI and with it, and scores
# the whole person as well.
# LARGE_VIDEO is the same video in a larger size. It is only used for scoring: then the detail that the upscaler has
# invented is compared with the true one. KEEP must be the same as before.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/methods/orbit_splat/config.sh"
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 1; }
video="$(realpath "$1")"; out="$root/outputs/real/$2"; work="$root/work/real/$2"; truth="$work/turn"
fit="$WORK_DIR/fit-venv/bin"
cd "$root"
run() { env PATH="$root/work/tools-venv/bin:$PATH" python "$@"; }
cut_out() { [ -d "$1/masks" ] || env PATH="$fit:$PATH" python methods/orbit_splat/cut_out.py "$1"; }

base=video; start="$out/splat.ply"; options=()
if [ -f "$out/clips_video.ply" ]; then
  base=clips_video; start="$out/clips.ply"; options=(--sharp-start --sharp-below "${LOWEST:-0}")
fi
heads="$work/heads"
[ -f "$heads/heads.json" ] || run tools/sharp_heads.py cut "$video" "$out/video.json" "$work/turn" "$heads"
[ -d "$heads/upscaled" ] || methods/video_upscale/upscale.sh "$heads" "$heads/upscaled" "${SIZE:-1024}"
[ -f "$heads/frames.json" ] || run tools/sharp_heads.py finish "$heads" "$heads/upscaled"
cut_out "$heads"
splats=("$base=$out/$base.ply")
version() {  # NAME [options]
  local name="$1"; shift
  [ -f "$out/$name.ply" ] || run tools/fit_video.py "$start" "$work/turn" "$work/camera.json" "$out/$name.ply" "${options[@]}" "$@"
  splats+=("$name=$out/$name.ply")
}
if [ -n "${PLAIN:-}" ]; then
  [ -f "$heads/plain/frames.json" ] || run tools/sharp_heads.py finish "$heads" --plain --output "$heads/plain"
  cut_out "$heads/plain"
  version "${base}_plain" --sharp-heads "$heads/plain"
fi
version "${base}_sharp" --sharp-heads "$heads"
if [ -n "${FINER:-}" ]; then
  version "${base}_finer" --finer "$FINER"
  version "${base}_finer_exact" --finer "$FINER" --perceptual-weight 0
  version "${base}_finer_sharp" --finer "$FINER" --sharp-heads "$heads"
fi

finer=(--finer 4)  # these splats have more detail than the frames
if [ $# -ge 3 ]; then
  truth="$work/truth"; finer=()
  first="$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))[0]['frame'])" "$work/shots/frames.json")"
  kept="$(python3 -c "import json, sys; print(*(r['frame'] for r in json.load(open(sys.argv[1]))['frames'] if r['kept']))" "$work/turn/frames.json")"
  [ -f "$truth/frames.json" ] || run tools/video_frames.py "$(realpath "$3")" "$truth" --first "$first" --keep $kept --every 100000
  cut_out "$truth"
fi
# All with the movements of the first fit, which none of the enlarged heads has touched.
run tools/score_video.py "$out/$base.json" "$truth" "$out/sharp_frames.jpg" "${splats[@]}" "${finer[@]}" | tee "$out/sharp_scores.md"
if [ -n "${FINER:-}" ]; then
  echo "The whole person:"
  run tools/score_video.py "$out/$base.json" "$truth" "$out/whole_frames.jpg" "${splats[@]}" "${finer[@]}" --whole --height 1080 | tee "$out/whole_scores.md"
fi
