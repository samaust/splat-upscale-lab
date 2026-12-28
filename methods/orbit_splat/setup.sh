#!/usr/bin/env bash
# Install what turns one video frame into a splat: ComfyUI with MiniMax H3 and an orbit LoRA (42 GB of
# weights), and the orbit code of samaust/actionmeshv2. Needs uv, git and an NVIDIA GPU with 24 GB or more.
#   setup.sh          everything
#   setup.sh orbit    only ComfyUI and its weights
#   setup.sh fit      only ActionMeshV2
# ORBIT_MODEL=ref2va gets the version of H3 for methods/multi_orbit instead, without the orbit LoRA.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
part="${1:-all}"; model="${ORBIT_MODEL:-fl2va}"
mkdir -p "$WORK_DIR"

clone() {  # URL COMMIT BRANCH FOLDER
  [ -d "$4/.git" ] || git clone -q --branch "$3" "$1" "$4"
  git -C "$4" checkout -q "$2"
}

if [ "$part" != fit ]; then
  clone "$COMFYUI_URL" "$COMFYUI_COMMIT" master "$COMFYUI"
  venv="$WORK_DIR/comfy-venv"
  [ -d "$venv" ] || uv venv --python 3.12 "$venv"
  VIRTUAL_ENV="$venv" uv pip install -r "$COMFYUI/requirements.txt" huggingface_hub
  "$venv/bin/hf" download Comfy-Org/MiniMax-H3 --local-dir "$COMFYUI/models" \
    "diffusion_models/minimax_h3_${model}_pruned_int8_convrot.safetensors" \
    text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
    vae/minimax_h3_video_vae_int8_convrot.safetensors
  [ "$model" != fl2va ] || "$venv/bin/hf" download pablodawson/MiniMax-H3-360-Orbit-LoRA minimax_h3_flf2v_lora_v1.safetensors \
    --local-dir "$COMFYUI/models/loras"
  "$venv/bin/python" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('ComfyUI is ready')"
fi

if [ "$part" != orbit ]; then
  clone "$ACTIONMESH_URL" "$ACTIONMESH_COMMIT" main "$SRC_DIR"
  git -C "$SRC_DIR" submodule update -q --init --recursive
  venv="$WORK_DIR/fit-venv"
  [ -d "$venv" ] || uv venv --python 3.11 "$venv"
  export VIRTUAL_ENV="$venv"
  uv pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
  uv pip install -r "$SRC_DIR/requirements.txt" pycolmap setuptools==69.5.1 wheel ninja jaxtyping rich
  export PATH="$venv/bin:$PATH"
  uv pip install --no-deps -e "$SRC_DIR"
  uv pip install gsplat==1.5.3 --no-binary gsplat --no-build-isolation
  "$venv/bin/python" -c "
import torch, pycolmap
from gsplat.cuda._backend import _C
from actionmeshv2.orbit import training
assert torch.cuda.is_available(), 'no GPU'
print('Splat fitting is ready on', torch.cuda.get_device_name(0))"
fi
