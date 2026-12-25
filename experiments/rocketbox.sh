#!/usr/bin/env bash
# Fit a low-resolution splat of a Rocketbox character, upscale it, and score everything on true renders.
# Usage: experiments/rocketbox.sh [CHARACTER]      e.g. Male_Adult_13
# Optional: RENDER_THREADS=N limits Blender's CPU threads.
# Run tools/setup.sh and methods/anchorsplat/setup.sh first. Steps already done are skipped.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="${1:-Male_Adult_13}"
data="$root/work/rocketbox-renders/$name"
out="$root/outputs/rocketbox/$name"
python="$root/work/tools-venv/bin/python"
export PATH="$root/work/tools-venv/bin:$PATH"  # gsplat calls ninja if it still has to compile
mkdir -p "$out"

if [ ! -f "$data/transforms_face.json" ]; then
  source_dir="$root/work/rocketbox"
  [ -d "$source_dir/.git" ] || git clone --depth 1 --filter=blob:none --no-checkout \
    https://github.com/microsoft/Microsoft-Rocketbox "$source_dir"
  git -C "$source_dir" checkout HEAD -- "Assets/Avatars/Adults/$name"
  blender="$root/work/blender-venv"
  if [ ! -d "$blender" ]; then
    uv venv --python 3.11 "$blender"
    VIRTUAL_ENV="$blender" uv pip install bpy==5.0.1 numpy
  fi
  "$blender/bin/python" "$root/data/rocketbox/render.py" "$source_dir/Assets/Avatars/Adults/$name" "$data" \
    --threads "${RENDER_THREADS:-0}"
fi

[ -f "$out/low.ply" ] || "$python" "$root/tools/fit_splat.py" "$data" "$out/low.ply" --size 256
[ -f "$out/ceiling.ply" ] || "$python" "$root/tools/fit_splat.py" "$data" "$out/ceiling.ply"
for variant in 1x 20x; do
  [ -f "$out/anchorsplat_$variant.ply" ] ||
    "$root/methods/anchorsplat/upscale.sh" "$out/low.ply" "$out/anchorsplat_$variant.ply" "$variant"
done
# Two things to compare with: a fix that needs no AI, and the 20x result without its invisible part.
[ -f "$out/low_filled.ply" ] ||
  "$python" "$root/tools/adjust_splat.py" "$out/low.ply" "$out/low_filled.ply" --fill-gaps "$data" --size 256
[ -f "$out/anchorsplat_20x_pruned.ply" ] ||
  "$python" "$root/tools/adjust_splat.py" "$out/anchorsplat_20x.ply" "$out/anchorsplat_20x_pruned.ply" --min-opacity 0.05
"$python" "$root/tools/compare_splats.py" "$data" "$out/comparison" \
  low="$out/low.ply" \
  low_filled="$out/low_filled.ply" \
  anchorsplat_1x="$out/anchorsplat_1x.ply" \
  anchorsplat_20x="$out/anchorsplat_20x.ply" \
  20x_pruned="$out/anchorsplat_20x_pruned.ply" \
  ceiling="$out/ceiling.ply"
