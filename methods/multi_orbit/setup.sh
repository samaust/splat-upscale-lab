#!/usr/bin/env bash
# Add to methods/orbit_splat what several clips need: the Ref2VA version of MiniMax H3 (21 GB) and two LoRAs.
# The LoRA for the vertical clips is gated: accept its terms on Hugging Face, and set HF_TOKEN to a token that can
# read gated repositories. Its terms do not cover use in the EU, the UK, South Korea or the USA.
# Also installs methods/orbit_splat, without the model that only the single orbit needs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../orbit_splat/config.sh"
[ "${1:-all}" = fit ] || : "${HF_TOKEN:?set it to a token that can read yama-kiyo/MiniMax-H3-ORB360-Vertical-LoRA}"
ORBIT_MODEL=ref2va "$REPO_ROOT/methods/orbit_splat/setup.sh" "${1:-all}"
[ "${1:-all}" != fit ] || exit 0

hf="$WORK_DIR/comfy-venv/bin/hf"; loras="$COMFYUI/models/loras"; prompts="$WORK_DIR/prompts"
"$hf" download MATLOWAI/MiniMax-H3-ORB360-CardSpin minimax_h3_orb360_step1500.safetensors --local-dir "$loras"
"$hf" download MATLOWAI/MiniMax-H3-ORB360-CardSpin prompts/orbit_3ref_caption.txt --local-dir "$WORK_DIR"
"$hf" download yama-kiyo/MiniMax-H3-ORB360-Vertical-LoRA orb360_vertical_v0.1_s3000.safetensors SHA256SUMS --local-dir "$loras"
(cd "$loras" && sha256sum -c SHA256SUMS)
python3 "$REPO_ROOT/methods/multi_orbit/prompts.py" "$prompts/orbit_3ref_caption.txt"
echo "The clips are ready to be made"
