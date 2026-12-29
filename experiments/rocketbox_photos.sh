#!/usr/bin/env bash
# Upscale a splat with its original photos: SRGS, SplatSuRe and simpler ways.  experiments/rocketbox_photos.sh [CHARACTER]
# Needs tools/setup.sh and the setups of anchorsplat, video_upscale, srgs and splatsure in methods/.
# Finished steps are skipped. Optional: RENDER_THREADS=N, STEPS=30000 (of SRGS and SplatSuRe).
#
# 120 photos of 256 pixels: half show the whole body, a quarter the upper body and a quarter the head, all with one
# zoom. So a pixel covers 4 times less of the face in the nearest photos than in the farthest, and SplatSuRe should
# need AI on the legs but not on the face. Everything is scored on true views of 1024 pixels.
#
#   low          fitted to the small photos: the splat to improve
#   anchorsplat  low, upscaled without its photos
#   refit_*      low, refitted to enlarged photos with tools/refine_splat.py, which also checks the small ones
#   low_large    fitted to the small photos too, but drawn at 1024 pixels and reduced to compare; no AI
#   ..._long     the same with 30,000 steps
#   fit_*        made anew from the enlarged photos with tools/fit_splat.py, which also checks the small ones
#   srgs         made anew by SRGS, which enlarges the photos with SwinIR and trusts them everywhere
#   splatsure_*  made anew by SplatSuRe, with photos enlarged by SwinIR or by SeedVR2, one by one
#   ..._all, small_only   the same program with the enlarged photos everywhere, or nowhere
#   refit_true   low, refitted to the true photos at 1024 pixels: what a perfect upscaler would give
#   few_*        the same with only every fifth photo, 24 in all
#   ceiling      fitted to those true photos in one go
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="${1:-Male_Adult_13}"
other="${OTHER:-Male_Adult_02}"  # yardstick for the likeness score
data="$root/work/rocketbox-renders/$name"
out="$root/outputs/rocketbox/$name/photos"
photos="$root/work/rocketbox-photos/$name"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
for method in anchorsplat seedvr2 srgs splatsure; do
  [ -d "work/$method" ] || { echo "Run the setup of $method first" >&2; exit 1; }
done
mkdir -p "$out"

sets=()
for set in test face mixed; do [ -f "$data/transforms_$set.json" ] || sets+=("$set"); done
if [ "${#sets[@]}" -gt 0 ]; then
  source_dir="work/rocketbox"
  [ -d "$source_dir/.git" ] || git clone --depth 1 --filter=blob:none --no-checkout \
    https://github.com/microsoft/Microsoft-Rocketbox "$source_dir"
  git -C "$source_dir" checkout HEAD -- "Assets/Avatars/Adults/$name"
  if [ ! -d work/blender-venv ]; then
    uv venv --python 3.11 work/blender-venv
    VIRTUAL_ENV="$root/work/blender-venv" uv pip install bpy==5.0.1 numpy
  fi
  work/blender-venv/bin/python data/rocketbox/render.py "$source_dir/Assets/Avatars/Adults/$name" "$data" \
    --threads "${RENDER_THREADS:-0}" --sets "${sets[@]}"
fi

[ -f "$photos/colmap/sparse/0/points3D.ply" ] || python tools/photo_set.py make "$data" "$photos" --set mixed --size 256
[ -d "$photos/bicubic" ] || python tools/enlarge_frames.py "$photos" "$photos/bicubic"
[ -d "$photos/swinir" ] || work/srgs/venv/bin/python methods/srgs/enlarge.py "$photos" "$photos/swinir"
[ -d "$photos/seedvr2" ] || BATCH=1 OVERLAP=0 methods/video_upscale/upscale.sh "$photos" "$photos/seedvr2"
for kind in swinir seedvr2; do
  [ -d "$photos/colmap/images_$kind" ] || python tools/photo_set.py add "$photos" "$photos/$kind" "$kind"
done

[ -f "$out/low.ply" ] || python tools/fit_splat.py "$photos" "$out/low.ply" --set frames --close-ups
[ -f "$out/ceiling.ply" ] || python tools/fit_splat.py "$data" "$out/ceiling.ply" --set mixed --close-ups
[ -f "$out/anchorsplat.ply" ] || methods/anchorsplat/upscale.sh "$out/low.ply" "$out/anchorsplat.ply" 20x
for kind in bicubic swinir seedvr2 true; do
  [ -f "$out/refit_$kind.ply" ] ||
    python tools/refine_splat.py "$out/low.ply" "$out/refit_$kind.ply" "$photos=$photos/$kind"
done
[ -f "$out/low_large.ply" ] || python tools/fit_splat.py "$photos" "$out/low_large.ply" --set frames --close-ups --draw-size 1024
[ -f "$out/low_large_long.ply" ] ||
  python tools/fit_splat.py "$photos" "$out/low_large_long.ply" --set frames --close-ups --draw-size 1024 --steps 30000
[ -f "$out/fit_swinir_long.ply" ] || python tools/fit_splat.py "$photos" "$out/fit_swinir_long.ply" --set frames --close-ups \
  --enlarged "$photos/swinir" --steps 30000
for kind in swinir seedvr2; do
  [ -f "$out/fit_$kind.ply" ] || python tools/fit_splat.py "$photos" "$out/fit_$kind.ply" --set frames --close-ups --enlarged "$photos/$kind"
done
few="$photos-few"
[ -f "$few/colmap/sparse/0/points3D.ply" ] || python tools/photo_set.py make "$data" "$few" --set mixed --size 256 --every 5
[ -d "$few/swinir" ] || work/srgs/venv/bin/python methods/srgs/enlarge.py "$few" "$few/swinir"
[ -d "$few/seedvr2" ] || BATCH=1 OVERLAP=0 methods/video_upscale/upscale.sh "$few" "$few/seedvr2"
[ -f "$out/few_low.ply" ] || python tools/fit_splat.py "$few" "$out/few_low.ply" --set frames --close-ups
[ -f "$out/few_low_large.ply" ] || python tools/fit_splat.py "$few" "$out/few_low_large.ply" --set frames --close-ups --draw-size 1024
for kind in swinir seedvr2 true; do
  [ -f "$out/few_fit_$kind.ply" ] ||
    python tools/fit_splat.py "$few" "$out/few_fit_$kind.ply" --set frames --close-ups --enlarged "$few/$kind"
done
[ -f "$out/srgs.ply" ] || methods/srgs/train.sh "$photos" "$out/srgs.ply"
for kind in swinir seedvr2; do
  [ -f "$out/splatsure_$kind.ply" ] || methods/splatsure/train.sh "$photos" "$kind" "$out/splatsure_$kind.ply"
  [ -f "$out/splatsure_${kind}_all.ply" ] || USE=all methods/splatsure/train.sh "$photos" "$kind" "$out/splatsure_${kind}_all.ply"
done
[ -f "$out/splatsure_swinir_1.7.ply" ] ||
  THRESHOLD=1.7 methods/splatsure/train.sh "$photos" swinir "$out/splatsure_swinir_1.7.ply"
[ -f "$out/small_only.ply" ] || USE=none methods/splatsure/train.sh "$photos" swinir "$out/small_only.ply"

splats=()
for splat in low low_large low_large_long anchorsplat refit_bicubic refit_swinir refit_seedvr2 fit_swinir fit_swinir_long \
  fit_seedvr2 small_only srgs splatsure_swinir splatsure_swinir_1.7 splatsure_swinir_all splatsure_seedvr2 splatsure_seedvr2_all ceiling refit_true few_low few_low_large few_fit_swinir few_fit_seedvr2 few_fit_true; do splats+=("$splat=$out/$splat.ply"); done
python tools/compare_splats.py "$data" "$out/comparison" "${splats[@]}"
extra=()
[ -f "$root/work/rocketbox-renders/$other/transforms_face.json" ] && extra=(--other "$root/work/rocketbox-renders/$other")
python tools/likeness.py "$data" "${extra[@]}" "${splats[@]}" | tee "$out/comparison/likeness.md"
