#!/usr/bin/env bash
# Upscale the video of an orbit made by tools/orbit_frames.py:  upscale.sh ORBIT_DIR OUT_DIR [SIZE]
# OUT_DIR gets one PNG per frame. Optional settings:
#   SEEDVR2_MODEL=seedvr2_ema_3b_fp16.safetensors   see `inference_cli.py --help` for the others
#   BATCH=33     frames handled together (4n+1); more is steadier but needs more GPU memory
#   OVERLAP=4    frames blended between batches
#   SEED=42
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 1; }
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$root/work/seedvr2"
input="$(realpath "$1")/video.mkv"; output="$(realpath -m "$2")"; size="${3:-1024}"

rm -rf "$output.partial" && mkdir -p "$output.partial" "$work/models"
"$work/venv/bin/python" "$work/ComfyUI-SeedVR2_VideoUpscaler/inference_cli.py" "$input" \
  --output "$output.partial" --output_format png --model_dir "$work/models" \
  --dit_model "${SEEDVR2_MODEL:-seedvr2_ema_3b_fp16.safetensors}" --resolution "$size" \
  --batch_size "${BATCH:-33}" --uniform_batch_size --temporal_overlap "${OVERLAP:-4}" --seed "${SEED:-42}" \
  --dit_offload_device cpu --vae_offload_device cpu --vae_encode_tiled --vae_decode_tiled

# The tool may add a folder level; keep only the pictures, in order.
mkdir -p "$output"
find "$output.partial" -name '*.png' | sort | while read -r file; do mv "$file" "$output/"; done
rm -rf "$output.partial"
echo "$(find "$output" -name '*.png' | wc -l) frames in $output"
