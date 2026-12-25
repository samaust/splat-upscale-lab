# Shared settings, sourced by the other scripts. Every value can be overridden from the environment.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
METHOD_DIR="$REPO_ROOT/methods/anchorsplat"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/work/anchorsplat}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/outputs/anchorsplat}"
SRC_DIR="$WORK_DIR/AnchorSplat"
VENV="$WORK_DIR/venv"

ANCHORSPLAT_URL="https://github.com/zhude233/AnchorSplat.git"
ANCHORSPLAT_COMMIT="7a15ce68fdf426ab16d87087c10f8102abb03da1"
HF_BASE="https://huggingface.co"

# Pointcept imports modules we never run (see README); the stubs satisfy those imports.
export PYTHONPATH="$METHOD_DIR/stubs${PYTHONPATH:+:$PYTHONPATH}"
