#!/usr/bin/env bash
# Make a splat from small photos and enlarged ones with SplatSuRe:  train.sh PHOTO_SET NAME OUTPUT.ply
# PHOTO_SET is a folder made by tools/photo_set.py, with the enlarged photos added to it as NAME.
# Optional:
#   USE=needed    the enlarged photos count only where no nearer photo exists. That is the method itself.
#   USE=all       they count everywhere, for comparison
#   USE=none      they do not count at all, for comparison
#   THRESHOLD=1.1 how much nearer another photo must be, as in the authors' script
#   STEPS=30000
#   SEED=0        another number takes the photos in another order, to see what is chance
# The first splat, from the small photos alone, and the weights are kept in PHOTO_SET/splatsure for the next run.
set -euo pipefail
[ $# -eq 3 ] || { sed -n '2,11p' "$0"; exit 1; }
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$root/work/splatsure"
set_dir="$(realpath "$1")"; data="$set_dir/colmap"; name="$2"; output="$(realpath -m "$3")"
steps="${STEPS:-30000}"; threshold="${THRESHOLD:-1.1}"
[ -d "$data/images_$name" ] || { echo "Add the enlarged photos first: tools/photo_set.py add $1 FOLDER $name" >&2; exit 1; }
seed="${SEED:-0}"
small="$set_dir/splatsure/small_$steps"; [ "$seed" = 0 ] || small="${small}_seed$seed"
weights="weights_$threshold"
case "${USE:-needed}" in
  needed) how=(--weight_maps_path "$small/$weights") ;;
  all) how=(--full_sr) ;;
  none) how=(--no_sr) ;;
  *) echo "USE is needed, all or none" >&2; exit 1 ;;
esac
run="$(mktemp -d "$work/run.XXXXXX")"
trap 'rm -rf "$run"' EXIT
python=("$work/venv/bin/python" "$root/tools/with_seed.py" "$seed")
cd "$work/SplatSuRe"
common=(-s "$data" -r 1 --eval --white_background --iterations "$steps")
if [ "${USE:-needed}" = needed ] && [ ! -f "$small/$weights/done" ]; then
  mkdir -p "$small"
  [ -f "$small/point_cloud/iteration_$steps/point_cloud.ply" ] ||
    "${python[@]}" train_lr.py "${common[@]}" -m "$small" --disable_viewer --test_iterations "$steps" --save_iterations "$steps"
  "${python[@]}" weight_maps.py "${common[@]}" -m "$small" --weight_maps_dirname "$weights" --ratio_threshold "$threshold"
  touch "$small/$weights/done"
fi
"${python[@]}" train.py "${common[@]}" -m "$run" --images "images_$name" --img_ext png --upscale 4 "${how[@]}" --disable_viewer \
  --test_iterations "$steps" --save_iterations "$steps"
mkdir -p "$(dirname "$output")"
cp "$run/point_cloud/iteration_$steps/point_cloud.ply" "$output"
echo "Saved $output"
