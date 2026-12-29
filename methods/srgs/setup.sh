#!/usr/bin/env bash
# Install SRGS: pinned source with its SwinIR upscaler, the original 3DGS renderer, and an environment.
# Needs uv, git, an NVIDIA GPU and the CUDA 11.8 toolkit. All of it is for non-commercial research only.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$root/work/srgs"
mkdir -p "$work"

clone() {  # URL COMMIT FOLDER
  [ -d "$3/.git" ] || git clone --quiet "$1" "$3"
  git -C "$3" checkout --quiet "$2"
  git -C "$3" submodule update --quiet --init --recursive
}
clone https://github.com/XiangFeng66/SRGS "a80754ffeb9ca6a905efb7141b1a801f3f16d16e" "$work/SRGS"
# SRGS does not include these two. They are the ones of the original 3DGS code.
clone https://github.com/graphdeco-inria/diff-gaussian-rasterization 59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d "$work/renderer"
clone https://gitlab.inria.fr/bkerbl/simple-knn.git 86710c2d4b46680c02301765dd79e465819c8f19 "$work/simple-knn"

[ -d "$work/venv" ] || uv venv --python 3.10 "$work/venv"
export VIRTUAL_ENV="$work/venv" PATH="$work/venv/bin:$PATH"
uv pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
uv pip install "numpy<2" "setuptools<70" wheel ninja plyfile tqdm timm==0.9.16 pillow
# simple-knn forgets a header that newer compilers insist on.
NVCC_APPEND_FLAGS="-include cfloat" uv pip install --no-build-isolation "$work/renderer" "$work/simple-knn"
python -c "
import torch
from diff_gaussian_rasterization import _C
from simple_knn import _C
assert torch.cuda.is_available(), 'no GPU'
print('SRGS is ready on', torch.cuda.get_device_name(0))"
