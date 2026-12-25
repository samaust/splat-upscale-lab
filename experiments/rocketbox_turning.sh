#!/usr/bin/env bash
# Fit a splat to a made-up video of a turning character, where the truth is known.
#   experiments/rocketbox_turning.sh [CHARACTER]
# Needs experiments/rocketbox.sh, for the low-resolution start splat and the test pictures.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="${1:-Male_Adult_13}"
data="$root/work/rocketbox-renders/$name"; film="$root/work/rocketbox-turning/$name"; out="$root/outputs/rocketbox/$name"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
[ -f "$out/low.ply" ] || { echo "Run experiments/rocketbox.sh $name first" >&2; exit 1; }
[ -f "$film/truth.json" ] || "$root/work/blender-venv/bin/python" data/rocketbox/turning.py \
  "$root/work/rocketbox/Assets/Avatars/Adults/$name" "$film" --threads "${THREADS:-8}"
[ -f "$out/turning.ply" ] || python tools/fit_video.py "$out/low.ply" "$film" "$film/camera.json" "$out/turning.ply"
python experiments/turning_accuracy.py "$film/truth.json" "$out/turning.json" | tee "$out/turning.md"
python tools/score_video.py "$out/turning.json" "$film" "$out/turning.jpg" low="$out/low.ply" turning="$out/turning.ply" | tee -a "$out/turning.md"
python tools/likeness.py "$data" low="$out/low.ply" turning="$out/turning.ply" | tee -a "$out/turning.md"
