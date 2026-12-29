#!/usr/bin/env bash
# Install EDGAR: pinned source, environment and weights (9 GB), which are all for non-commercial use only.
# Needs uv and an NVIDIA GPU.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$root/work/edgar"
source_dir="$work/edgar-code"; weights="$work/weights"
commit="d368404a5d9418716bd4ca43861306a78c01d4c1"
mkdir -p "$weights"

fetch() {  # URL FILE SHA256
  [ -f "$2" ] && return
  curl -fL --retry 3 --no-progress-meter -o "$2.partial" "$1"
  echo "$3  $2.partial" | sha256sum -c --quiet
  mv "$2.partial" "$2"
}

[ -d "$source_dir/.git" ] || git clone https://github.com/kwanyun/edgar-code "$source_dir"
git -C "$source_dir" checkout --quiet "$commit"
[ -d "$work/venv" ] || uv venv --python 3.10 "$work/venv"
export VIRTUAL_ENV="$work/venv"
uv pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install "$source_dir" "numpy<2" "setuptools<80"

if [ ! -f "$weights/edgar_exp6.pt" ]; then
  fetch https://github.com/kwanyun/edgar-checkpoint/releases/download/v1.0/edgar_exp6.zip "$weights/edgar_exp6.zip" \
    7868a59bb379aab2ed7bbe80f7fbaf03a87789ff3f76b70f3e08fa265d7df4bb
  "$work/venv/bin/python" -m zipfile -e "$weights/edgar_exp6.zip" "$weights/unpacked"
  mv "$(find "$weights/unpacked" -name edgar_exp6.pt | head -1)" "$weights/edgar_exp6.pt"
  rm "$weights/edgar_exp6.zip"
fi
name="sapiens_0.3b_epoch_1600_torchscript.pt2"
fetch "https://huggingface.co/facebook/sapiens-pretrain-0.3b-torchscript/resolve/41f19116d3200448dad6bd10f4b0f18e7602de05/$name" \
  "$weights/$name" 96c6b78fd21c5854225615a1927eb9fa40149154b3df9c9d7523bbae954a8b6c
"$work/venv/bin/python" - "$weights/sd-turbo" <<'PY'
import sys

import torch
from edgar.model import EDGAR  # noqa: F401
from huggingface_hub import snapshot_download

snapshot_download("stabilityai/sd-turbo", revision="b261bac6fd2cf515557d5d0707481eafa0485ec2", local_dir=sys.argv[1],
                  allow_patterns=["*/*.json", "tokenizer/*", "unet/diffusion_pytorch_model.safetensors",
                                  "vae/diffusion_pytorch_model.safetensors", "text_encoder/model.safetensors", "LICENSE.md"])
assert torch.cuda.is_available(), "no GPU"
print("EDGAR is ready on", torch.cuda.get_device_name(0))
PY
