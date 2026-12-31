"""Sharpen the face of a splat, from several real photos or from one photo and AI side views.

Three real photos, front and both sides (best):

    python tools/sharpen_face.py input.ply output.ply --photos front.jpg left.jpg right.jpg

One real photo, with the sides sharpened by AI:

    python tools/sharpen_face.py input.ply output.ply --photos front.jpg

Two real photos, with AI for the side that is missing:

    python tools/sharpen_face.py input.ply output.ply --photos front.jpg left.jpg --side-views ai --turn 45 0

Where the photos were taken from is worked out by locate_photos.py. Look at WORK_DIR/placed/check.jpg to
see if it is right. For photos with known cameras, --photos takes a folder of square pictures of the same
size instead, on a transparent or white background. Their cameras are in transforms_<folder name>.json
beside it, in the NeRF/Blender convention. Z is up, and lengths are in the splat's units, here metres.

AI side views need methods/side_views/setup.sh and a GPU with 48 GB. With --model edgar they need
methods/edgar/setup.sh instead, a GPU with 16 GB, and come from 26 angles instead of 2. Look at
WORK_DIR/chosen/tries.jpg before trusting them: the sides are a guess. The splat outside --radius around the
head is not changed.
"""
import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from refine_splat import cut_finer, keep_changes_near, load_pair, load_photos, looked_at, perceptual_loss, refine, seen_by
from splats import load_ply, save_ply

ROOT = Path(__file__).resolve().parents[1]
# EDGAR repairs a view in under a second and holds the pose, so it can cover the whole front of the head.
AROUND = [[turn, tilt] for tilt in (0, 15, -15) for turn in range(-60, 61, 15) if turn or tilt]


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="splat to sharpen, best after AnchorSplat")
    parser.add_argument("output")
    group = parser.add_argument_group("photos")
    group.add_argument("--photos", required=True, nargs="+", metavar="PHOTO",
                       help="real photos, the front one first; or one folder with known cameras, e.g. DATA/closeup")
    group.add_argument("--fov", type=float, nargs="+", metavar="DEGREES",
                       help="width of view of the photos, one number or one per photo (default: from EXIF, or estimated)")
    group.add_argument("--ignore-exif", action="store_true", help="for photos that were cropped: estimate the zoom")
    group.add_argument("--same-zoom", action="store_true", help="one camera at one zoom took all photos, like frames of "
                       "a video: estimate one zoom for all of them")
    group.add_argument("--max-error", type=float, default=0.02, metavar="PART",
                       help="refuse photos that match the splat worse than this part of the face's height (default: 0.02)")
    group.add_argument("--use", type=int, nargs="+", metavar="INDEX",
                       help="which pictures of the folder, counted from 0 in the order of the camera file (default: all). "
                            "The first should show the face from the front")
    group.add_argument("--side-views", choices=("auto", "real", "ai"), default="auto",
                       help="real: use only the photos. ai: add AI-sharpened views to them. "
                            "auto (default): ai for one photo, real for more")
    group.add_argument("--correct-cameras", action="store_true", help="fix small errors in the photos' cameras; "
                       "not with AI views, whose cameras are exact")
    group = parser.add_argument_group("where the head is")
    group.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"),
                       help="middle of the head (default: where the photos' cameras look)")
    group.add_argument("--distance", type=float, help="from the first photo's camera to the head, instead of --center")
    group.add_argument("--radius", type=float, help="nothing further than this from the middle changes (default: 1.2 "
                       "times the height of the face, or 0.2 for a folder)")
    group = parser.add_argument_group("AI side views")
    group.add_argument("--turn", type=float, nargs=2, action="append", metavar=("DEGREES", "TILT"),
                       help="a view to add, as degrees around and up from the first photo; repeat for more. A positive "
                            "turn goes to the right of someone facing the person (default: -45 0 and 45 0; for edgar, "
                            "every 15 degrees up to 60 to each side and 15 up and down)")
    group.add_argument("--model", choices=("qwen", "klein", "edgar"), default="qwen",
                       help="qwen and klein paint a new picture, edgar repairs the blurry one")
    group.add_argument("--tries", type=int, help="pictures per view; the best one is kept (default: 2, for edgar 1)")
    group.add_argument("--real-share", type=float, metavar="PART",
                       help="part of the refit for the real photos together (default: every picture counts the same; "
                            "for edgar 0.33, because it makes so many)")
    group.add_argument("--start", type=float, default=1.0,
                       help="below 1, e.g. 0.9, paints over the blurry view: safer pose, less sharp")
    group.add_argument("--views-from", metavar="input|photos|SPLAT",
                       help="what to draw the blurry views from. input: the splat as it is (default for qwen and klein). "
                            "photos: after a first refit to the real photos alone, which is sharp from the front and "
                            "damaged at the sides (default for edgar, which repairs just that). Or another splat in the "
                            "same place")
    group.add_argument("--reuse-views", action="store_true", help="take the AI views of the last run from WORK_DIR")
    group.add_argument("--ai-python", help=argparse.SUPPRESS)
    group = parser.add_argument_group("refit")
    group.add_argument("--original", help="splat that the result must still match from afar: the one before "
                                          "upscaling, if there is one (default: the input)")
    group.add_argument("--body", metavar="SPLAT", help="take everything outside --radius from this splat of the same "
                       "person in the same place. The refit then also closes the seam between the two")
    group.add_argument("--film", help="folder made by orbit_frames.py from that splat, to save time")
    group.add_argument("--steps", type=int, default=4000)
    group.add_argument("--shape-rate", type=float,
                       help="how fast shapes change compared with colours (default: 0.1 up to 3 views, 0.4 with --finer, 1 for more)")
    group.add_argument("--finer", type=float, metavar="PIXELS", help="first cut the head's Gaussians until none is wider than "
                       "this in the photos; brings out pores and hair, but makes the splat larger")
    group.add_argument("--perceptual-weight", type=float, default=0.1)
    group.add_argument("--seed", type=int, default=0, help="another number repeats everything with other chances, also the AI views")
    group.add_argument("--resolution", type=int, default=1024, help="picture size for the match from afar")
    group.add_argument("--work-dir", help="for the film, the AI views and all tries (default: OUTPUT without .ply, plus _work)")
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.photos]
    args.locate = not (len(paths) == 1 and paths[0].is_dir())
    info = {}
    if args.locate:
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            parser.error(f"Not found: {', '.join(missing)}")
        if args.use:
            parser.error("--use is for a folder; name only the photos to use")
        if args.fov and len(args.fov) not in (1, len(paths)):
            parser.error("--fov takes one number, or one per photo")
        count = len(paths)
    else:
        args.photos = paths[0]
        cameras = args.photos.parent / f"transforms_{args.photos.name}.json"
        if not cameras.is_file():
            parser.error(f"{cameras} not found: give the photos themselves to have their cameras worked out")
        if args.fov or args.ignore_exif or args.same_zoom:
            parser.error("--fov, --ignore-exif and --same-zoom are for photos, not for a folder with known cameras")
        info = json.loads(cameras.read_text())
        count = len(info["frames"])
    if args.body and not Path(args.body).is_file():
        parser.error(f"--body: {args.body} is not found")
    args.use = args.use or list(range(count))
    if len(set(args.use)) < len(args.use) or not all(0 <= i < count for i in args.use):
        parser.error(f"--use takes different numbers from 0 to {count - 1}")
    if args.side_views == "auto":
        args.side_views = "ai" if len(args.use) == 1 else "real"
    if args.center and args.distance:
        parser.error("Give --center or --distance, not both")
    if len(args.use) == 1 and not (args.locate or "head" in info or args.center or args.distance):
        parser.error("One photo does not tell how far the head is: add --center X Y Z or --distance LENGTH")
    if args.locate and args.distance:
        parser.error("--distance is for a folder; the distance to the head is worked out for photos")
    edgar = args.model == "edgar"
    args.method = "edgar" if edgar else "side_views"
    args.ai_python = args.ai_python or str(ROOT / f"work/{args.method}/venv/bin/python")
    if args.side_views == "ai":
        if args.correct_cameras:
            parser.error("--correct-cameras works with real photos only")
        if not args.reuse_views and not Path(args.ai_python).is_file():
            parser.error(f"Run methods/{args.method}/setup.sh first, or use --side-views real")
        if edgar and args.start != 1:
            parser.error("--start is for qwen and klein: edgar always works on the blurry view")
        if args.real_share is not None and not 0 < args.real_share < 1:
            parser.error("--real-share is a part between 0 and 1")
        args.turn = args.turn or (AROUND if edgar else [[-45, 0], [45, 0]])
        args.tries = args.tries or (1 if edgar else 2)
        args.real_share = args.real_share or (0.33 if edgar else None)
        args.views_from = args.views_from or ("photos" if edgar else "input")
        if args.views_from not in ("input", "photos") and not Path(args.views_from).is_file():
            parser.error(f"--views-from takes input, photos or a splat, and {args.views_from} is not found")
    elif args.turn or args.reuse_views or args.views_from:
        parser.error("--turn, --views-from and --reuse-views need --side-views ai")
    args.work_dir = Path(args.work_dir) if args.work_dir else Path(args.output).with_suffix("").with_name(
        Path(args.output).stem + "_work")
    return args


def head(photos, center=None, distance=None):
    """Middle of the head, and how far in front of the first camera it is."""
    camera = torch.linalg.inv(photos["viewmats"][0])
    position, forward = camera[:3, 3], camera[:3, 2]
    if center:
        middle = torch.tensor(center, device=position.device)
    elif distance:
        middle = position + distance * forward
    else:
        middle = looked_at(photos["viewmats"])
    distance = torch.dot(middle - position, forward).item()
    if distance <= 0:
        raise SystemExit("The head is behind the first photo's camera: check --center and the cameras")
    return middle.tolist(), distance


def find_cameras(args, splat):
    """The photos as a folder with known cameras."""
    from locate_photos import place

    placed = args.work_dir / "placed"
    shutil.rmtree(placed, ignore_errors=True)
    fovs = args.fov * len(args.photos) if args.fov and len(args.fov) == 1 else args.fov
    if place(splat, args.photos, placed, fovs, args.center, max_error=args.max_error, ignore_exif=args.ignore_exif,
             same_zoom=args.same_zoom) < len(args.photos):
        raise SystemExit("Not every photo could be placed: run again without the ones that were left out")
    return placed / "photos"


def run_editor(args, views, photo, out_dir):
    painter = [] if args.method == "edgar" else ["--model", args.model, "--start", str(args.start)]
    subprocess.run([args.ai_python, str(ROOT / f"methods/{args.method}/sharpen.py"), str(views), str(photo), str(out_dir),
                    "--seeds", str(args.tries), "--first-seed", str(args.seed * args.tries), *painter], check=True)


def add_side_views(args, shown, distance):
    """A set with the real photos and the AI views that kept the pose, drawn from the splat that is `shown`."""
    from orbit_frames import film
    from pick_views import likeness_scorer, pick, table
    from side_views import turned

    chosen, views, tries = (args.work_dir / name for name in ("chosen", "views", "tries"))
    if args.reuse_views:
        if not (chosen / "transforms_photos.json").is_file():
            raise SystemExit(f"No AI views in {chosen}: run once without --reuse-views")
        return chosen / "photos"
    for old in (chosen, views, tries):  # leftovers would be mistaken for new pictures
        shutil.rmtree(old, ignore_errors=True)
    folder = args.photos
    info = json.loads((folder.parent / f"transforms_{folder.name}.json").read_text())
    first = info["frames"][args.use[0]]
    camera = np.array(first["transform_matrix"])
    film(shown, views, [turned(camera, *turn, distance) for turn in args.turn],
         first.get("camera_angle_x", info["camera_angle_x"]), info["w"])
    run_editor(args, views, folder.parent / first["file_path"], tries)
    rows = pick(views, tries, folder, chosen, likeness_scorer(), args.use[0], also=args.use[1:],
                real_share=args.real_share)
    text = table(rows)
    (chosen / "tries.md").write_text(text + "\n")
    print(text)
    kept = {row["view"] for row in rows if row.get("chosen")}
    for i, (turn, tilt) in enumerate(args.turn, 1):
        if i not in kept:
            print(f"Left out the view at {turn:g} {tilt:g}: every try changed the pose. More --tries may help.")
    if not kept:
        raise SystemExit(f"No usable AI view. See {chosen / 'tries.jpg'}, then try more --tries or --start 0.9")
    print(f"Check the AI views in {chosen / 'tries.jpg'}")
    return chosen / "photos"


def main(argv=None):
    args = options(argv)
    splat = load_ply(args.input)
    if args.locate:
        args.photos = find_cameras(args, splat)
    photos = load_photos(args.photos)
    photos = {**photos, **{k: photos[k][args.use] for k in ("color", "alpha", "viewmats", "Ks", "share") if k in photos}}
    info = json.loads((args.photos.parent / f"transforms_{args.photos.name}.json").read_text())
    center, distance = head(photos, args.center or (None if args.distance else info.get("head")), args.distance)
    radius = args.radius or 1.2 * info.get("face_height", 0.2 / 1.2)
    if args.body:
        splat = keep_changes_near(load_ply(args.body), splat, center, radius)
    print(f"{len(args.use)} real photo(s), {args.side_views} side views, head at {' '.join(f'{c:.3f}' for c in center)}")
    orbit_dir = args.film
    if not orbit_dir:
        from orbit_frames import film, framing, orbit

        original = load_ply(args.original) if args.original else splat
        middle, size = framing(original)
        orbit_dir, fov = args.work_dir / "film", math.radians(30)
        film(original, orbit_dir, orbit(middle, size / math.sin(fov / 2) * 1.02, 121, 2, -15, 45), fov, 256)
    pairs = [load_pair(orbit_dir, size=args.resolution)]
    perceptual = perceptual_loss() if args.perceptual_weight else None

    def refit(photos):
        count = len(photos["color"])
        rate = args.shape_rate if args.shape_rate is not None else 1.0 if count > 3 else 0.4 if args.finer else 0.1
        print(f"Refitting to {count} views, shape rate {rate:g}")
        start = splat
        if args.finer:
            sizes, directions = seen_by(splat, [(v, K, photos["size"]) for v, K in zip(photos["viewmats"], photos["Ks"])])
            sizes[(splat["means"] - torch.tensor(center, device=sizes.device)).norm(dim=1) > radius] = torch.inf
            start = cut_finer(splat, args.finer * sizes, directions, depth=4)
            print(f"Cut {len(splat['means']):,} Gaussians into {len(start['means']):,}")
        result = refine(start, pairs, args.steps, 1.0, perceptual, args.perceptual_weight, photos=photos,
                        correct_cameras=args.correct_cameras, shape_rate=rate, seed=args.seed)
        return keep_changes_near(splat, result, center, radius)

    if args.side_views == "ai":
        if args.reuse_views or args.views_from == "input":
            shown = splat
        elif args.views_from == "photos":
            shown = refit(photos)
            save_ply(args.work_dir / "photos_only.ply", shown)
        else:
            shown = load_ply(args.views_from)
        photos = load_photos(add_side_views(args, shown, distance))
    save_ply(args.output, refit(photos))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
