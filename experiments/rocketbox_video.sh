#!/usr/bin/env bash
# Upscale the low-resolution Rocketbox splat with a video upscaler (the SuperGaussian recipe).
# Usage: experiments/rocketbox_video.sh [CHARACTER]
# Needs experiments/rocketbox.sh to have run, and methods/video_upscale/setup.sh. Finished steps are skipped.
#
# Stage 1 films the whole body at 256 px, enlarges the video 4 times and refits the splat to it.
# Stage 2 films the head of the stage 1 splat close up, enlarges that too, and refits to both.
# Changes further than 16 cm from the head centre are dropped (added after the published results).
# `*_plain` does the same with ordinary bicubic enlargement, to show what the AI adds.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="${1:-Male_Adult_13}"
other="${OTHER:-Male_Adult_02}"        # yardstick for the likeness score
head="${HEAD_CENTER:-0 -0.05 1.65}"    # metres; fits standing Rocketbox adults
data="$root/work/rocketbox-renders/$name"
out="$root/outputs/rocketbox/$name"
video="$out/video"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
[ -f "$out/low.ply" ] || { echo "Run experiments/rocketbox.sh $name first" >&2; exit 1; }

[ -f "$video/body/video.mkv" ] || python tools/orbit_frames.py "$out/low.ply" "$video/body"
for kind in ai plain; do
  enlarge() {  # ORBIT OUT_DIR
    [ -d "$2" ] && return
    if [ "$kind" = ai ]; then methods/video_upscale/upscale.sh "$1" "$2"; else python tools/enlarge_frames.py "$1" "$2"; fi
  }
  enlarge "$video/body" "$video/body_$kind"
  [ -f "$out/video_${kind}_stage1.ply" ] ||
    python tools/refine_splat.py "$out/low.ply" "$out/video_${kind}_stage1.ply" "$video/body=$video/body_$kind"
  [ -f "$video/head_${kind}_in/video.mkv" ] ||
    python tools/orbit_frames.py "$out/video_${kind}_stage1.ply" "$video/head_${kind}_in" \
      --look-at $head --radius 0.24 --elevation -10 30
  enlarge "$video/head_${kind}_in" "$video/head_$kind"
  [ -f "$out/video_${kind}_stage2.ply" ] ||
    python tools/refine_splat.py "$out/video_${kind}_stage1.ply" "$out/video_${kind}_stage2.ply" \
      "$video/body=$video/body_$kind" "$video/head_${kind}_in=$video/head_$kind" \
      --only-near $head 0.16
done

splats=(low="$out/low.ply" anchorsplat_20x="$out/anchorsplat_20x.ply"
  plain_stage2="$out/video_plain_stage2.ply" ai_stage1="$out/video_ai_stage1.ply"
  ai_stage2="$out/video_ai_stage2.ply" ceiling="$out/ceiling.ply")
python tools/compare_splats.py "$data" "$out/comparison_video" "${splats[@]}"
extra=()
[ -f "$root/work/rocketbox-renders/$other/transforms_face.json" ] && extra=(--other "$root/work/rocketbox-renders/$other")
python tools/likeness.py "$data" "${extra[@]}" "${splats[@]}" | tee "$out/comparison_video/likeness.md"
