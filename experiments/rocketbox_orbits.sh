#!/usr/bin/env bash
# Do four extra clips that go over and under a person improve a splat made with AI from pictures?
#   experiments/rocketbox_orbits.sh [CHARACTER]
# Needs tools/setup.sh, methods/multi_orbit/setup.sh and HF_TOKEN. The clips take about 50 minutes on an A40.
#
# MiniMax H3 gets four true pictures of the character and makes an orbit and four vertical clips. PICTURES=1 gives it
# only the front, PICTURES=2 also the back. The splats are scored on views between the given pictures:
#   orbit      from the orbit alone
#   averaged   from all frames of all clips, as if they agreed
#   corrected  from all clips, with a correction for each (tools/fit_clips.py)
# TRUE_CLIPS=1 adds `ceiling`: the same as corrected, but with clips drawn from the character itself.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/methods/orbit_splat/config.sh"
name="${1:-Male_Adult_13}"; count="${PICTURES:-4}"
truth="$root/work/rocketbox-orbits/$name"; clips="$truth/clips$count"; views="$truth/views$count"
out="$root/outputs/rocketbox-orbits/$name/pictures$count"
subject="${SUBJECT:-man in a grey zip sweater with a black and white argyle front, blue jeans and brown shoes, with his arms held out}"
tools="$root/work/tools-venv/bin"; fit="$WORK_DIR/fit-venv/bin"
cd "$root"
mkdir -p "$out"
run() { env PATH="$tools:$PATH" python "$@"; }

source_dir="$root/work/rocketbox"; blender="$root/work/blender-venv"; character="$source_dir/Assets/Avatars/Adults/$name"
if [ ! -d "$character" ]; then
  [ -d "$source_dir/.git" ] || git clone --depth 1 --filter=blob:none --no-checkout \
    https://github.com/microsoft/Microsoft-Rocketbox "$source_dir"
  git -C "$source_dir" checkout HEAD -- "Assets/Avatars/Adults/$name"
fi
if [ ! -d "$blender" ]; then
  uv venv --python 3.11 "$blender"
  VIRTUAL_ENV="$blender" uv pip install bpy==5.0.1 numpy
fi
[ -f "$truth/transforms_head_above.json" ] || "$blender/bin/python" data/rocketbox/clips.py "$character" "$truth" --check --threads "${THREADS:-8}"
[ -f "$truth/transforms_face.json" ] || "$blender/bin/python" data/rocketbox/render.py "$character" "$truth" --sets face --threads "${THREADS:-8}"

case "$count" in 1) given=(000);; 2) given=(000 180);; 4) given=(000 090 180 270);; *) echo "PICTURES must be 1, 2 or 4" >&2; exit 1;; esac
given=("${given[@]/#/"$truth/references/"}"); given=("${given[@]/%/.png}")
if [ ! -f "$clips/frames.json" ]; then
  methods/orbit_splat/with_comfyui.sh "$out/comfyui.log" "$tools/python" methods/multi_orbit/make_clips.py "$clips" \
    --pictures "${given[@]}" --subject "$subject" --prompt "$WORK_DIR/prompts/orbit_3ref_caption.txt" \
    --comfyui "$COMFYUI" --server "http://127.0.0.1:$PORT" --seed "${SEED:-20260926}"
fi
[ -d "$clips/masks" ] || env PATH="$fit:$PATH" python methods/orbit_splat/cut_out.py "$clips"
[ -f "$views/transforms_clips.json" ] || env PATH="$fit:$PATH" python methods/multi_orbit/find_cameras.py "$clips" "$views"
cp "$views/cameras.md" "$out/"

splats=()
splat() {  # NAME VIEWS [options]
  local name="$1" from="$2"; shift 2
  [ -f "$out/raw/$name.ply" ] || run tools/fit_clips.py "$from" "$out/raw/$name.ply" "$@"
  [ -f "$out/$name.ply" ] || run tools/align_splat.py "$out/raw/$name.ply" "$truth" "$out/$name.ply" | tee "$out/raw/$name-aligned.txt"
  splats+=("$name=$out/$name.ply")
}
splat orbit "$views" --only orbit --correct
splat averaged "$views" --correct --orbit-share 0 --from-height 0 --steady 0
splat corrected "$views"
if [ -n "${TRUE_CLIPS:-}" ]; then
  [ -f "$truth/true/frames.json" ] || "$blender/bin/python" data/rocketbox/clips.py "$character" "$truth/true" --clips --threads "${THREADS:-8}"
  [ -f "$truth/true_views/transforms_clips.json" ] || env PATH="$fit:$PATH" python methods/multi_orbit/find_cameras.py "$truth/true" "$truth/true_views"
  splat ceiling "$truth/true_views"
fi
{
  cat "$out/cameras.md"
  for item in "${splats[@]}"; do printf '\n%s\n\n' "${item%%=*}"; cat "$out/raw/${item%%=*}.md"; done
  printf '\nThe whole body\n\n'
  run tools/compare_splats.py "$truth" "$out/comparison" "${splats[@]}" --sets front side back above below
  printf '\nThe head\n\n'
  run tools/compare_splats.py "$truth" "$out/comparison-head" "${splats[@]}" --sets face head_above
  printf '\nLikeness\n\n'
  run tools/likeness.py "$truth" "${splats[@]}"
} | tee "$out/scores.md"
