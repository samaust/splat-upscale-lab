#!/usr/bin/env bash
# Install AnchorSplat: pinned source, Python 3.8 environment and checksum-verified weights.
# Needs Linux, an NVIDIA GPU (RTX 30 series or newer) and a CUDA 11.8 toolkit to compile gsplat.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

command -v uv >/dev/null || { echo "uv is required: pip install uv" >&2; exit 1; }
command -v nvcc >/dev/null || { echo "nvcc (CUDA 11.8 toolkit) is required" >&2; exit 1; }
mkdir -p "$WORK_DIR"

if [ ! -d "$SRC_DIR/.git" ]; then
  git clone "$ANCHORSPLAT_URL" "$SRC_DIR"
fi
git -C "$SRC_DIR" checkout --quiet "$ANCHORSPLAT_COMMIT"
git -C "$SRC_DIR" submodule update --init --depth 1

[ -d "$VENV" ] || uv venv --python 3.8 "$VENV"
source "$VENV/bin/activate"

uv pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
# Versions from AnchorSplat's environment.yml.
uv pip install \
  absl-py==2.3.0 addict==2.4.0 einops==0.8.1 gin-config==0.5.0 h5py==3.11.0 lpips==0.1.4 \
  matplotlib==3.7.5 nerfacc==0.5.3 numpy==1.24.1 opencv-python-headless==4.11.0.86 pillow==10.2.0 \
  plyfile==1.0.3 PyYAML==6.0.2 scipy==1.10.1 spconv-cu118==2.3.6 tensorboard==2.14.0 \
  tensorboardX==2.6.2.2 termcolor==2.4.0 timm==1.0.15 torch-geometric==2.6.1 tqdm==4.67.1 \
  wandb==0.20.1 setuptools==69.5.1 wheel ninja packaging
uv pip install --find-links https://data.pyg.org/whl/torch-2.1.0+cu118.html \
  torch-scatter==2.1.2+pt21cu118 torch-cluster==1.6.3+pt21cu118 torch-sparse==0.6.18+pt21cu118
# Required by the default model but missing from environment.yml.
uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8%2Bcu118torch2.1cxx11abiFALSE-cp38-cp38-linux_x86_64.whl"
# These two compile against the installed PyTorch.
uv pip install --no-build-isolation \
  "git+https://github.com/rahul-goel/fused-ssim@328dc9836f513d00c4b5bc38fe30478b4435cbb5" \
  "git+https://github.com/nerfstudio-project/gsplat.git@2ddee2a7d62d079dc2e169b5aca86c795db9753e"
uv pip install --no-build-isolation "$SRC_DIR/third_party/Pointcept"

mkdir -p "$SRC_DIR/checkpoints"
cd "$SRC_DIR/checkpoints"
for name in anchorsplat_20x.pth anchorsplat_1x.pth; do
  [ -f "$name" ] || curl -fL --retry 3 -o "$name" "$HF_BASE/de233/AnchorSplat/resolve/main/$name"
done
sha256sum -c <<'SUMS'
ad05f8b965c002c1f62cea53e4ce10ed4804bbc433375afa5f411f236d1b79a3  anchorsplat_20x.pth
85899b43ca8954fa470398232076aa18c9e32812fb1e097e0e28ccb37247e7b0  anchorsplat_1x.pth
SUMS

cd "$SRC_DIR"
python -c "
import torch, flash_attn, gsplat, spconv.pytorch, torch_scatter
from models.feature_predictor import FeaturePredictor
assert torch.cuda.is_available(), 'No CUDA GPU visible'
print('AnchorSplat is ready on', torch.cuda.get_device_name(0))"
