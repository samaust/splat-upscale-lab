#!/usr/bin/env bash
# Install the image editing models' environment. Weights (16 GB for klein, 58 GB for qwen) download on first use.
# Needs uv and an NVIDIA GPU.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
venv="$root/work/side_views/venv"
[ -d "$venv" ] || uv venv --python 3.12 "$venv"
export VIRTUAL_ENV="$venv"
uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install diffusers==0.43.0 transformers==5.27.1 accelerate==1.16.0 sentencepiece protobuf pillow
"$venv/bin/python" -c "
import torch
from diffusers import Flux2KleinPipeline, QwenImageEditPlusPipeline
assert torch.cuda.is_available(), 'no GPU'
print('Image editing is ready on', torch.cuda.get_device_name(0))"
