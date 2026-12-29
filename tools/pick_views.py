"""Clean up AI-sharpened side views, keep the best try of each, and add the real photo to the set.

    python tools/pick_views.py VIEWS SHARPENED DATA/closeup OUT_DIR

VIEWS comes from side_views.py and SHARPENED from methods/side_views/sharpen.py or methods/edgar/sharpen.py. Each try is moved
back onto the splat's drawing, because image editors tend to shift or resize a picture slightly, and
gets back the drawing's broad colours. The best try is the one that looks most like the real photo to
a face recognition model. A view is left out if every try of it changed the pose. OUT_DIR/photos can then be given to `refine_splat.py --photos`.

--truth DATA/closeup 1 2 also scores every try against the true pictures. It never affects the choice.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read(path, size=None):
    """RGB on white, as floats."""
    picture = Image.open(path).convert("RGBA")
    if size and picture.size != (size, size):
        picture = picture.resize((size, size), Image.LANCZOS)
    rgba = np.asarray(picture, dtype=np.float32) / 255
    return rgba[..., :3] * rgba[..., 3:] + 1 - rgba[..., 3:]


def align(picture, drawing, blur=1 / 128):
    """Move, resize or skew the picture so its broad shapes lie on the drawing's. Also returns the largest shift."""
    size = len(drawing)
    grey = [cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), (0, 0), blur * size) for p in (drawing, picture)]
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        _, warp = cv2.findTransformECC(*grey, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, stop, None, 1)
    except cv2.error:  # nothing in common
        return picture, float("inf")
    middle = np.array([[a, b, 1] for a in (0.25, 0.75) for b in (0.25, 0.75)], dtype=np.float32) * [size, size, 1]
    shift = np.linalg.norm(middle @ warp.T - middle[:, :2], axis=1).max()
    layers = np.concatenate([picture, np.ones((size, size, 1), np.float32)], 2)
    moved = cv2.warpAffine(layers, warp, (size, size), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP).clip(0, 1)
    moved, known = moved[..., :3], (moved[..., 3:] > 0.99).astype(np.float32)
    return moved * known + drawing * (1 - known), float(shift)  # the drawing fills any strip left empty


def restore_colours(picture, drawing, blur=3 / 128):
    """Broad colours from the drawing, which are right, and detail from the picture."""
    broad = [cv2.GaussianBlur(p, (0, 0), blur * len(p)) for p in (drawing, picture)]
    result = (picture + broad[0] - broad[1]).clip(0, 1)
    # A background that was white stays white, instead of catching a glow from the outline.
    background = ((picture.min(axis=2, keepdims=True) - 0.95) / 0.04).clip(0, 1)
    return result * (1 - background) + background


def likeness_scorer():
    import torch
    from facenet_pytorch import InceptionResnetV1
    from likeness import embed
    from splats import DEVICE

    model = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)

    @torch.no_grad()
    def score(a, b):
        return torch.nn.functional.cosine_similarity(
            *(embed(model, torch.from_numpy(p)[None].to(DEVICE)) for p in (a, b))).item()

    return score


def pick(views, sharpened, photos, out_dir, score, photo=0, max_shift=0.05, truth=None, also=(), real_share=None):
    """Writes the chosen set and a picture of all the tries. Returns one row of scores per try.

    The set starts with the real photo that the tries are compared with, then has the ones in `also`. `real_share` is
    the part of the refit that the real ones get together. Without it, all pictures count the same.
    """
    views, photos, out_dir = Path(views), Path(photos), Path(out_dir)
    info = json.loads((photos.parent / f"transforms_{photos.name}.json").read_text())
    drawn = json.loads((views / "transforms_frames.json").read_text())
    size = info["w"]

    def zoom(frame):
        return frame.get("camera_angle_x", info["camera_angle_x"])

    if drawn["w"] != size or abs(drawn["camera_angle_x"] - zoom(info["frames"][photo])) > 1e-6:
        raise ValueError("The views and the photo must have the same size and field of view")
    (out_dir / "photos").mkdir(parents=True, exist_ok=True)
    frames = []
    for i in (photo, *also):
        real = info["frames"][i]
        path = f"photos/{len(frames):03d}.png"
        Image.open(photos.parent / real["file_path"]).save(out_dir / path)
        frames.append({**real, "file_path": path, "camera_angle_x": zoom(real)})
    reference = read(photos.parent / info["frames"][photo]["file_path"])
    rows, strips = [], []
    for i, frame in enumerate(drawn["frames"]):
        drawing = read(views / frame["file_path"])
        true = read(photos.parent / info["frames"][truth[i]]["file_path"]) if truth else None
        tries = []
        for path in sorted(Path(sharpened).glob(f"{Path(frame['file_path']).stem}_*.png")):
            moved, shift = align(read(path, size), drawing)
            picture = restore_colours(moved, drawing)
            row = {"view": i + 1, "try": path.stem.split("_")[-1], "shift": shift, "like the photo": score(picture, reference)}
            if truth:
                row["like the truth"] = score(picture, true)
            tries.append((row, picture))
        if not tries:
            raise ValueError(f"No sharpened pictures for {frame['file_path']} in {sharpened}")
        # A try that had to move a lot changed the pose or the framing.
        usable = [t for t in tries if t[0]["shift"] <= max_shift * size]
        if usable:
            best = max(usable, key=lambda t: t[0]["like the photo"])
            best[0]["chosen"] = True
            path = f"photos/{len(frames):03d}.png"
            Image.fromarray((best[1] * 255).round().astype(np.uint8)).save(out_dir / path)
            frames.append({"file_path": path, "transform_matrix": frame["transform_matrix"],
                           "camera_angle_x": drawn["camera_angle_x"]})
        rows += [row for row, _ in tries]
        strips.append([drawing, *(p for _, p in tries), true if truth else reference])
        if truth:
            rows.append({"view": i + 1, "try": "splat", "shift": 0.0, "like the photo": score(drawing, reference),
                         "like the truth": score(drawing, true)})
            rows.append({"view": i + 1, "try": "truth", "shift": 0.0, "like the photo": score(true, reference),
                         "like the truth": 1.0})
    if real_share and len(frames) > 1 + len(also):
        real = 1 + len(also)
        for i, frame in enumerate(frames):
            frame["share"] = real_share / real if i < real else (1 - real_share) / (len(frames) - real)
    (out_dir / "transforms_photos.json").write_text(json.dumps({**info, "frames": frames}, indent=1))
    sheet = [np.concatenate([cv2.resize(p, (384, 384), interpolation=cv2.INTER_AREA) for p in strip], 1) for strip in strips]
    width = max(s.shape[1] for s in sheet)
    sheet = [np.pad(s, ((0, 0), (0, width - s.shape[1]), (0, 0)), constant_values=1) for s in sheet]
    beside = max(1, round((len(sheet) * 384 / width) ** 0.5))  # many views go side by side
    sheet += [np.ones_like(sheet[0])] * (-len(sheet) % beside)
    sheet = np.concatenate([np.concatenate(sheet[i:i + beside], 1) for i in range(0, len(sheet), beside)])
    Image.fromarray((sheet * 255).round().astype(np.uint8)).save(out_dir / "tries.jpg", quality=92)
    return rows


def table(rows):
    columns = [c for c in ("shift", "like the photo", "like the truth") if c in rows[0]]
    lines = ["| View | Try | " + " | ".join(c.capitalize() for c in columns) + " | |",
             "| ---: | --- |" + " ---: |" * len(columns) + " --- |"]
    for row in rows:
        cells = [f"{row[c]:.1f} px" if c == "shift" else f"{row[c]:.3f}" for c in columns]
        lines.append(f"| {row['view']} | {row['try']} | " + " | ".join(cells) + f" | {'chosen' if row.get('chosen') else ''} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("views")
    parser.add_argument("sharpened")
    parser.add_argument("photos", help="set with the real photo, e.g. DATA/closeup")
    parser.add_argument("out_dir")
    parser.add_argument("--photo", type=int, default=0, help="which photo of the set (default: the first)")
    parser.add_argument("--truth", type=int, nargs="+", metavar="INDEX",
                        help="pictures of the photo set taken from the same places as the views, to score the tries")
    parser.add_argument("--real-share", type=float, help="part of the refit for the real photo, e.g. 0.33 with many views")
    args = parser.parse_args()
    rows = pick(args.views, args.sharpened, args.photos, args.out_dir, likeness_scorer(), args.photo, truth=args.truth,
                real_share=args.real_share)
    text = table(rows)
    (Path(args.out_dir) / "tries.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
