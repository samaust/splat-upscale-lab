#!/usr/bin/env bash
# One table for every method that can be scored against the truth.  experiments/scoreboard.sh [CHARACTER...]
# Needs tools/setup.sh and the setups of anchorsplat, video_upscale, side_views, edgar, srgs and splatsure in methods/.
#
# The start is the same for all: 120 photos of the whole person, reduced to 256 pixels, and a splat fitted to them.
# Everything is made RUNS times for each character, each time from a new start with other random numbers.
# Male_Adult_13 and Female_Adult_01 were used while the methods were set up here. The other two are new.
#
#   low, low_filled, anchorsplat, seedvr2       from the splat alone; `low` is the splat to improve
#   photo1, photo1_edgar, _qwen, _qwen_edgar    from anchorsplat and one sharp photo of the face
#   photos3, photos3_edgar                      from anchorsplat and three
#   photos3_body                                the same with the body of seedvr2 around the head
#   seedvr2_photos3                             the same from seedvr2 alone, without anchorsplat
#   seedvr2_finer, photos3_body_finer           seedvr2 and photos3_body with smaller Gaussians, for pores and cloth
#   drawn_large, srgs, splatsure                from the 120 small photos, without the splat
#   ceiling                                     fitted to the same 120 photos at full size
#
# Optional:
#   RUNS="1 2"         the seeds
#   PARTS="..."        some of: prepare start splat photo combined qwen originals score. All others need `prepare` and `start`,
#                      and `combined` needs `splat`
#                      `splat`, `photo` and `originals` can run side by side; `qwen` needs 41 GB of GPU memory for itself
#   ONLY="..."         make only these splats, such as "low anchorsplat photos3"; what they are made from must be there too
#   SIZE=1024          pixels of the true pictures and of everything that is upscaled. The start has a quarter of that
#   FINER=4            how many pixels a Gaussian of the body may be wide in the "finer" splats
#   FINER_HEAD=3       how many pixels of the photos each small Gaussian on the head stands for
#   RESULTS=FOLDER     instead of outputs/scoreboard
#   RENDER_THREADS=N   limits Blender's CPU threads
# Characters named HSR... are scans of real people, see data/scans and experiments/real_scans.sh.
# Finished steps are skipped. A method that fails is reported at the end and does not stop the others.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
characters=("$@")
[ $# -gt 0 ] || characters=(Male_Adult_13 Female_Adult_01 Male_Adult_12 Female_Adult_15)
parts=" ${PARTS:-prepare start splat photo combined qwen originals score} "
results="$(realpath -m "${RESULTS:-$root/outputs/scoreboard}")"
finer="${FINER:-4}"; finer_head="${FINER_HEAD:-3}"
size="${SIZE:-1024}"; small=$((size / 4)); suffix=""; [ "$size" = 1024 ] || suffix="-$size"
export PATH="$root/work/tools-venv/bin:$PATH"
cd "$root"
failed=()

renders() {  # CHARACTER   The folder of its true pictures.
  case "$1" in HSR*) echo "$root/work/scan-renders$suffix/$1" ;; *) echo "$root/work/rocketbox-renders$suffix/$1" ;; esac
}

part() { [[ "$parts" == *" $1 "* ]]; }

make() {  # NAME COMMAND...   Makes $out/NAME.ply. OUT in the command stands for the file to write.
  local name="$1" target="$out/$1.ply" new="$out/$1.new.ply" began=$SECONDS command=() word; shift
  [ ! -f "$target" ] || return 0
  [[ -z "${ONLY:-}" || " $ONLY " == *" $name "* ]] || return 0
  for word in "$@"; do [ "$word" != OUT ] || word="$new"; command+=("$word"); done
  echo "== $character, run $seed: $name"
  if "${command[@]}" && mv "$new" "$target"; then  # a file that is only half written never counts as finished
    mkdir -p "$out/seconds"
    echo $((SECONDS - began)) > "$out/seconds/$name"
  else
    echo "== FAILED: $character, run $seed: $name" >&2
    failed+=("$character/run_$seed/$name")
  fi
}

prepare() {
  local source_dir="$root/work/rocketbox"
  if [ ! -f "$data/transforms_closeup.json" ]; then
    if [ ! -d work/blender-venv ]; then
      uv venv --python 3.11 work/blender-venv
      VIRTUAL_ENV="$root/work/blender-venv" uv pip install bpy==5.0.1 numpy
    fi
    local options=(--size "$size" --threads "${RENDER_THREADS:-0}")
    if [[ "$character" == HSR* ]]; then
      data/scans/download.sh "$character"
      work/blender-venv/bin/python data/scans/render_scan.py "work/scans/$character" "$data" --gpu "${options[@]}"
      return
    fi
    [ -d "$source_dir/.git" ] || git clone --depth 1 --filter=blob:none --no-checkout \
      https://github.com/microsoft/Microsoft-Rocketbox "$source_dir"
    git -C "$source_dir" checkout HEAD -- "Assets/Avatars/Adults/$character"
    work/blender-venv/bin/python data/rocketbox/render.py "$source_dir/Assets/Avatars/Adults/$character" "$data" \
      "${options[@]}"
  fi
}

reduce() {  # the small photos, for everything
  [ -f "$photos/colmap/sparse/0/points3D.ply" ] || python tools/photo_set.py make "$data" "$photos" --set train --size "$small"
}

enlarge() {  # the small photos, for srgs and splatsure
  if [ ! -f "$photos/enlarged" ]; then
    local began=$SECONDS
    work/srgs/venv/bin/python methods/srgs/enlarge.py "$photos" "$photos/swinir"
    python tools/photo_set.py add "$photos" "$photos/swinir" swinir
    echo $((SECONDS - began)) > "$photos/enlarged"
  fi
}

seedvr2() {  # OUTPUT.ply [options for the refit]
  local film="$out/work/film" output="$1"; shift
  [ -d "$film-large" ] || SEED="$seed" methods/video_upscale/upscale.sh "$film" "$film-large" "$size" || return 1
  python tools/refine_splat.py "$out/low.ply" "$output" "$film=$film-large" --seed "$seed" "$@"
}

sharpen() {  # NAME [options]   START is the splat to begin with
  local name="$1"; shift
  make "$name" python tools/sharpen_face.py "$out/${START:-anchorsplat}.ply" OUT --photos "$data/closeup" --distance 1.7 \
    --original "$out/low.ply" --film "$out/work/film" --work-dir "$out/work/$name" --resolution "$size" --seed "$seed" "$@"
}

score() {
  local splats=() name
  for name in low low_filled anchorsplat seedvr2 photo1 photo1_edgar photo1_qwen photo1_qwen_edgar photos3 photos3_edgar \
    photos3_body seedvr2_photos3 seedvr2_finer photos3_body_finer drawn_large srgs splatsure ceiling; do
    [ ! -f "$out/$name.ply" ] || splats+=("$name=$out/$name.ply")
  done
  [ "${#splats[@]}" -gt 0 ] || return 0
  if [ -f "$out/scores/likeness.json" ] && [ -z "$(find "$out" -maxdepth 1 -name '*.ply' -newer "$out/scores/likeness.json")" ]; then
    return 0
  fi
  local other=() person
  for person in "${characters[@]}"; do  # the yardstick for the likeness
    [ "$person" = "$character" ] || [ ! -f "$(renders "$person")/transforms_face.json" ] || other=(--other "$(renders "$person")")
  done
  python tools/compare_splats.py "$data" "$out/scores" "${splats[@]}"
  python tools/likeness.py "$data" "${other[@]}" "${splats[@]}" --json "$out/scores/likeness.json"
}

for seed in ${RUNS:-1 2}; do  # every character once before any of them twice, so that stopping early is still useful
  for character in "${characters[@]}"; do
    data="$(renders "$character")"
    photos="$root/work/scoreboard-photos$suffix/$character"
    out="$results/$character/run_$seed"
    mkdir -p "$out"
    if part prepare; then prepare; reduce; fi
    if part start; then
      make low python tools/fit_splat.py "$photos" OUT --set frames --seed "$seed"
      make low_filled python tools/adjust_splat.py "$out/low.ply" OUT --fill-gaps "$data" --size "$small"
      make anchorsplat methods/anchorsplat/upscale.sh "$out/low.ply" OUT 20x
      make ceiling python tools/fit_splat.py "$data" OUT --seed "$seed"
      [ -f "$out/work/film/transforms_frames.json" ] || python tools/orbit_frames.py "$out/low.ply" "$out/work/film" --size "$small" ||
        failed+=("$character/run_$seed/film")
    fi
    if part splat; then
      make seedvr2 seedvr2 OUT
      make seedvr2_finer seedvr2 OUT --finer "$finer"
    fi
    if part photo; then
      sharpen photo1 --use 0 --side-views real
      sharpen photo1_edgar --use 0 --model edgar
      sharpen photos3 --use 0 1 2
      sharpen photos3_edgar --use 0 1 2 --side-views ai --model edgar
    fi
    if part combined; then
      sharpen photos3_body --use 0 1 2 --body "$out/seedvr2.ply"
      sharpen photos3_body_finer --use 0 1 2 --body "$out/seedvr2_finer.ply" --finer "$finer_head" --steps 2400
      START=seedvr2 sharpen seedvr2_photos3 --use 0 1 2
    fi
    if part qwen; then
      sharpen photo1_qwen --use 0 --model qwen
      sharpen photo1_qwen_edgar --use 0 --model edgar --views-from "$out/photo1_qwen.ply"
    fi
    if part originals; then
      enlarge
      make drawn_large python tools/fit_splat.py "$photos" OUT --set frames --draw-size "$size" --steps 30000 --seed "$seed"
      make srgs env SEED="$seed" methods/srgs/train.sh "$photos" OUT
      mkdir -p "$out/seconds"
      cp "$photos/enlarged" "$out/seconds/swinir"
      make splatsure env SEED="$seed" methods/splatsure/train.sh "$photos" swinir OUT
    fi
    if part score; then score; fi
  done
done
if part score; then python tools/scoreboard.py "$results"; fi
[ "${#failed[@]}" -eq 0 ] || { echo "Failed: ${failed[*]}" >&2; exit 1; }
