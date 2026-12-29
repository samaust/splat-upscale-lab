#!/usr/bin/env bash
# Does EDGAR make a face sharp without changing the person?  experiments/rocketbox_edgar.sh [CHARACTER]
# Needs experiments/rocketbox.sh, tools/setup.sh and methods/edgar/setup.sh. Only the front photo is real.
#
# First EDGAR's pictures alone are compared with the truth, from the places of the seven other close-ups. Then splats
# are refitted to its views from all around the front, and scored together with the same photo without AI (`front`),
# with Qwen's two side views (`qwen`, if methods/side_views/setup.sh was run) and with three real photos (`real`).
# EDGAR repairs drawings of `front` (`edgar`), of the splat before the photo (`edgar_input`), of a refit to three
# real photos (`edgar_real`), or of `qwen` (`both`).
# Optional: REPEATS=2, how often to make each main version, to see how much is chance. PICTURES=0 skips the first part.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="${1:-Male_Adult_13}"
other="${OTHER:-Male_Adult_02}"
data="$root/work/rocketbox-renders/$name"
out="$root/outputs/rocketbox/$name"
work="$out/edgar"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
[ -f "$out/anchorsplat_20x.ply" ] || { echo "Run experiments/rocketbox.sh $name first" >&2; exit 1; }
mkdir -p "$work"

# From the front photo (10 degrees, -2 up) to the places of the other seven.
turns=(--turn -55 7 --turn 35 14 --turn -95 7 --turn 75 7 --turn -25 34 --turn 5 -20 --turn -50 32)
pictures() {  # START.ply
  local start views run way; start="$(basename "$1" .ply)"; views="$work/views_$start"
  [ -f "$views/transforms_frames.json" ] || python tools/side_views.py "$1" "$data/closeup" "$views" "${turns[@]}"
  for way in application training; do
    run="$work/pictures_${start}_$way"
    [ -f "$run/sharpened/done" ] || {
      "$root/work/edgar/venv/bin/python" methods/edgar/sharpen.py "$views" "$data/closeup/000.png" "$run/sharpened" \
        --seeds 2 --preprocessing "$way"
      touch "$run/sharpened/done"
    }
    echo "Pictures from $start, $way"
    python tools/pick_views.py "$views" "$run/sharpened" "$data/closeup" "$run" --truth 1 2 3 4 5 6 7
  done
}

splats=(low_filled="$out/low_filled.ply" anchorsplat="$out/anchorsplat_20x.ply")
sharpen() {  # NAME START [options]
  local target="$work/$1.ply" start="$2"; shift 2
  splats+=("$(basename "$target" .ply)=$target")
  [ -f "$target" ] || python tools/sharpen_face.py "$out/$start.ply" "$target" --photos "$data/closeup" --distance 1.7 \
    --original "$out/low.ply" "$@"
}
for ((i = 1; i <= ${REPEATS:-1}; i++)); do
  last=""; [ "$i" -gt 1 ] && last="_$i"
  sharpen "front$last" anchorsplat_20x --use 0 --side-views real
  sharpen "edgar$last" anchorsplat_20x --use 0 --model edgar
  sharpen "edgar_input$last" anchorsplat_20x --use 0 --model edgar --views-from input
  sharpen "real$last" anchorsplat_20x --use 0 1 2
done
sharpen edgar_real anchorsplat_20x --use 0 1 2 --side-views ai --model edgar  # does it add to three real photos?
if [ -x "$root/work/side_views/venv/bin/python" ]; then
  sharpen qwen anchorsplat_20x --use 0 --model qwen
  sharpen both anchorsplat_20x --use 0 --model edgar --views-from "$work/qwen.ply"  # EDGAR repairs what Qwen leaves
fi
[ "${PICTURES:-1}" = 0 ] || for start in "$out/low_filled.ply" "$out/anchorsplat_20x.ply" "$work/front.ply"; do pictures "$start"; done

python tools/compare_splats.py "$data" "$work/comparison" "${splats[@]}"
extra=()
[ -f "$root/work/rocketbox-renders/$other/transforms_face.json" ] && extra=(--other "$root/work/rocketbox-renders/$other")
python tools/likeness.py "$data" "${extra[@]}" "${splats[@]}" | tee "$work/comparison/likeness.md"
