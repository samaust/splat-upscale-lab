#!/usr/bin/env bash
# Reproduce the published scores on the 30-object 3DGS-SR test set (3.4 GB download).
# Usage: benchmark.sh [20x|1x]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
variant="${1:-20x}"
case "$variant" in
  20x) factor=20 ;;
  1x) factor=1 ;;
  *) echo "Variant must be 20x or 1x, not '$variant'" >&2; exit 1 ;;
esac

data="$WORK_DIR/data"
mkdir -p "$data/parts"
if [ ! -d "$data/3dgs-sr/test" ]; then
  dataset="$HF_BASE/datasets/de233/AnchorSplat-3DGS-SR-Test-30/resolve/main"
  curl -fL --retry 3 -o "$data/SHA256SUMS.txt" "$dataset/SHA256SUMS.txt"
  curl -fL --retry 3 -C - -o "$data/parts/3dgs_sr_test_30.tar.zst" "$dataset/parts/3dgs_sr_test_30.tar.zst"
  (cd "$data" && grep 'parts/3dgs_sr_test_30.tar.zst' SHA256SUMS.txt | sha256sum -c -)
  tar --zstd -xf "$data/parts/3dgs_sr_test_30.tar.zst" -C "$data"
fi

source "$VENV/bin/activate"
cd "$SRC_DIR"
result="$OUT_DIR/benchmark_$variant"
CHECKPOINT="checkpoints/anchorsplat_$variant.pth" POINT_MULTIPLY_FACTOR=$factor \
  TEST_DATA_DIR="$data/3dgs-sr/test" GPUS=0 NPROC=1 OUTPUT_DIR="$result" \
  bash scripts/evaluate_anchorsplat.sh
python "$METHOD_DIR/score.py" "$result" --variant "$variant"
