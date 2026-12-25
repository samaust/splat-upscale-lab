#!/usr/bin/env bash
# Environment for the shared tools (fitting and scoring), in work/tools-venv.
# Needs uv, an NVIDIA GPU and the CUDA 11.8 toolkit. gsplat compiles itself the first time it runs.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv="$root/work/tools-venv"
[ -d "$venv" ] || uv venv --python 3.11 "$venv"
export VIRTUAL_ENV="$venv"
uv pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
uv pip install --no-deps facenet-pytorch==2.6.0  # its declared torch version is too strict
uv pip install --no-deps mediapipe==0.10.21  # the last versions no longer come with their models
uv pip install absl-py==2.3.0 attrs==25.3.0 flatbuffers==25.2.10 "protobuf>=4.25.3,<5" matplotlib==3.10.3
uv pip install requests "numpy<2" setuptools==69.5.1 ninja gsplat==1.5.3 plyfile pillow lpips==0.1.4 imageio-ffmpeg opencv-python-headless==4.11.0.86 pytest
export PATH="$venv/bin:$PATH"  # gsplat calls ninja to compile itself
"$venv/bin/python" -c "
import torch
from gsplat.cuda._backend import _C
assert torch.cuda.is_available() and _C is not None, 'gsplat has no GPU support here'
print('Tools are ready on', torch.cuda.get_device_name(0))"
