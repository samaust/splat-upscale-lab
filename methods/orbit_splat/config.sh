# Shared settings, sourced by the other scripts. Every value can be overridden from the environment.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
METHOD_DIR="$REPO_ROOT/methods/orbit_splat"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/work/orbit_splat}"
SRC_DIR="$WORK_DIR/actionmeshv2"
COMFYUI="$WORK_DIR/ComfyUI"

ACTIONMESH_URL="https://github.com/samaust/actionmeshv2.git"
ACTIONMESH_COMMIT="75a514a"  # part of main since the branch orbit-splats was merged
COMFYUI_URL="https://github.com/comfyanonymous/ComfyUI.git"
COMFYUI_COMMIT="9d14e3326bcb3e7ada2afbd12ec6d19cd92c9935"
PORT="${PORT:-8199}"
