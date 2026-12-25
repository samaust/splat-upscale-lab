#!/usr/bin/env bash
# Upscale one 3DGS .ply:  upscale.sh INPUT.ply OUTPUT.ply [20x|1x] [inria|lgm|trellis]
#   20x  replaces each Gaussian with 20 (default)
#   1x   refines each Gaussian without adding any
# Optional: NORMALIZATION=auto|centered|bbox, MAX_INPUT_GAUSSIANS=N (random subsample of the input)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
[ $# -ge 2 ] || { sed -n '2,5p' "$0"; exit 1; }

input="$(realpath "$1")"; output="$(realpath -m "$2")"; variant="${3:-20x}"; format="${4:-inria}"
case "$variant" in
  20x) factor=20 ;;
  1x) factor=1 ;;
  *) echo "Variant must be 20x or 1x, not '$variant'" >&2; exit 1 ;;
esac

source "$VENV/bin/activate"
cd "$SRC_DIR"
python inference_external.py \
  --weights "checkpoints/anchorsplat_$variant.pth" \
  --input_ply "$input" --output_ply "$output" --model_type "$format" \
  --normalization "${NORMALIZATION:-auto}" \
  --max_input_gaussians "${MAX_INPUT_GAUSSIANS:-0}" \
  --gin_param "FeaturePredictor.point_multiply_factor=$factor"
python "$REPO_ROOT/tools/splat_stats.py" "$input" "$output"
