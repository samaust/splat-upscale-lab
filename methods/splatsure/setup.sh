#!/usr/bin/env bash
# Install SplatSuRe: pinned source with its own version of the 3DGS renderer, and an environment.
# Needs uv, git, an NVIDIA GPU and the CUDA 11.8 toolkit. All of it is for non-commercial research only.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$root/work/splatsure"
source_dir="$work/SplatSuRe"
commit="c1be268301318592d0e9d296b53f9daa36743428"
mkdir -p "$work"
[ -d "$source_dir/.git" ] || git clone --quiet https://github.com/pranav-asthana/SplatSuRe "$source_dir"
git -C "$source_dir" checkout --quiet "$commit"
# One part is listed with an address that needs a GitHub key; https works for everyone.
git -C "$source_dir" -c url.https://github.com/.insteadOf=git@github.com: submodule update --quiet --init --recursive \
  submodules/diff-gaussian-rasterization submodules/simple-knn submodules/fused-ssim

[ -d "$work/venv" ] || uv venv --python 3.10 "$work/venv"
export VIRTUAL_ENV="$work/venv" PATH="$work/venv/bin:$PATH"
uv pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
uv pip install "numpy<2" "setuptools<70" wheel ninja plyfile tqdm pillow opencv-python-headless==4.11.0.86
# simple-knn forgets a header that newer compilers insist on.
NVCC_APPEND_FLAGS="-include cfloat" uv pip install --no-build-isolation "$source_dir"/submodules/{diff-gaussian-rasterization,simple-knn,fused-ssim}
python -c "
import torch
from diff_gaussian_rasterization import _C
from simple_knn import _C
assert torch.cuda.is_available(), 'no GPU'
print('SplatSuRe is ready on', torch.cuda.get_device_name(0))"
