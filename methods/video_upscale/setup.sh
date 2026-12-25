#!/usr/bin/env bash
# Install the SeedVR2 video upscaler: pinned source and environment. Weights download on first use,
# and the tool checks their SHA-256 itself. Needs uv and an NVIDIA GPU.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$root/work/seedvr2"
source_dir="$work/ComfyUI-SeedVR2_VideoUpscaler"
commit="f7362118d67db1045f4374428a0f5c814c7d0b7a"

mkdir -p "$work"
[ -d "$source_dir/.git" ] || git clone https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler "$source_dir"
git -C "$source_dir" checkout --quiet "$commit"
[ -d "$work/venv" ] || uv venv --python 3.12 "$work/venv"
export VIRTUAL_ENV="$work/venv"
uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r "$source_dir/requirements.txt"
"$work/venv/bin/python" "$source_dir/inference_cli.py" --help > /dev/null
echo "SeedVR2 is ready"
