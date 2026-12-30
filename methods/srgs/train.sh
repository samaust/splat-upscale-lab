#!/usr/bin/env bash
# Make a splat from small photos with SRGS:  train.sh PHOTO_SET OUTPUT.ply
# PHOTO_SET is a folder made by tools/photo_set.py. SRGS enlarges its photos 4 times by itself, with SwinIR.
# Optional: STEPS=30000, SEED=0
set -euo pipefail
[ $# -eq 2 ] || { sed -n '2,4p' "$0"; exit 1; }
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$root/work/srgs"
data="$(realpath "$1")/colmap"; output="$(realpath -m "$2")"; steps="${STEPS:-30000}"
run="$(mktemp -d "$work/run.XXXXXX")"
trap 'rm -rf "$run"' EXIT
cd "$work/SRGS"  # it looks for the weights of SwinIR from here
"$work/venv/bin/python" "$root/tools/with_seed.py" "${SEED:-0}" train.py -s "$data" -m "$run" -r 1 --eval --white_background --iterations "$steps" \
  --test_iterations "$steps" --save_iterations "$steps" --port "$((20000 + RANDOM % 20000))"
mkdir -p "$(dirname "$output")"
cp "$run/point_cloud/iteration_$steps/point_cloud.ply" "$output"
echo "Saved $output"
