#!/usr/bin/env bash
# Start ComfyUI, run a command that uses it, and stop ComfyUI again.
#   methods/orbit_splat/with_comfyui.sh LOG COMMAND [ARGUMENTS]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
log="$(realpath -m "$1")"; shift
mkdir -p "$(dirname "$log")"
(cd "$COMFYUI" && exec "$WORK_DIR/comfy-venv/bin/python" main.py --port "$PORT" --disable-api-nodes --disable-all-custom-nodes) > "$log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null || true' EXIT
for _ in $(seq 120); do curl -s "localhost:$PORT/system_stats" > /dev/null && break; sleep 2; done
"$@"
