"""Compare splats with the frames of a video that were kept out of the fit.

    python tools/score_video.py MOTION.json FRAMES OUT.jpg NAME=PLY ...

MOTION.json and FRAMES are from fit_video.py. The splats must all be in the pose of the first frame. The position of
the body and the head in each kept frame starts between those of the frames around it, and is then improved for each
splat on its own, so that no splat has an advantage. Scores cover the head. Likeness is the agreement of a face
recognition model, only for frames that show the face. "Above" are frames from more than 25 degrees higher than the
first frame, from all sides. FRAMES may also be other pictures of the same moment, with a known "movement" for each,
as data/rocketbox/turning.py makes them, or the same frames in a larger size than those that were fitted.
A splat with finer detail than the frames needs --finer 4: it is then drawn with 4 x 4 times as many pixels and
averaged, as a camera does. Drawn straight at the small size, thin Gaussians flicker and edges get hard.
With --whole, the scores cover the whole person instead of the head, without the likeness.
"""
import argparse

import numpy as np
import torch
from compare_splats import label, lpips_metric, to_image
from PIL import Image
from splats import DEVICE, load_ply
from turning import Frames, View, align, averaged, between, head_views, load_motion

GROUPS = {"front": (0, 50), "side": (50, 115), "back": (115, 181), "above": None}
ABOVE = 25  # degrees higher than the camera of the first frame


def group_of(turn, height=0):
    """Which side of the head the camera sees."""
    if height > ABOVE:
        return "above"
    away = abs((turn + 180) % 360 - 180)
    return next(name for name, (low, high) in list(GROUPS.items())[:3] if low <= away < high)


def table(rows):
    """Markdown with the mean of each score, per group."""
    names = list(dict.fromkeys(r["name"] for r in rows))
    groups = [g for g in GROUPS if any(r["group"] == g for r in rows)]
    head = ["Likeness"] + [f"PSNR {g}" for g in groups] + [f"LPIPS {g}" for g in groups]
    lines = ["| Splat | " + " | ".join(head) + " |", "| --- |" + " ---: |" * len(head)]
    for name in names:
        own = [r for r in rows if r["name"] == name]
        like = [r["likeness"] for r in own if r["likeness"] is not None]
        cells = [f"{np.mean(like):.3f}" if like else ""]
        for key, form in (("psnr", ".1f"), ("lpips", ".3f")):
            cells += [format(np.mean([r[key] for r in own if r["group"] == g]), form) for g in groups]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motion")
    parser.add_argument("frames")
    parser.add_argument("picture")
    parser.add_argument("splats", nargs="+", metavar="NAME=PLY")
    parser.add_argument("--height", type=int, default=800, help="of the picture of the head, in pixels")
    parser.add_argument("--finer", type=int, default=1, help="draw with finer pixels and average them")
    parser.add_argument("--whole", action="store_true", help="score the whole person, not only the head")
    args = parser.parse_args(argv)
    from facenet_pytorch import InceptionResnetV1
    from locate_photos import FaceFinder, to_bytes

    motion, frames = load_motion(args.motion), Frames(args.frames, kept=True)
    if not len(frames):
        raise SystemExit(f"{args.frames} has no kept frames")
    larger = [a / b for a, b in zip(frames.size, motion["camera"]["size"])]
    if abs(larger[0] / larger[1] - 1) > 0.002:
        raise SystemExit(f"The frames have {frames.size} pixels, the camera {motion['camera']['size']}")
    motion["camera"] = {**motion["camera"], "size": frames.size, "focal": motion["camera"]["focal"] * larger[0]}
    faces, perceptual = FaceFinder(), lpips_metric()
    model = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
    camera, person = motion["camera"], motion["person"]
    known = [person.way_from(row["movement"]) if "movement" in row else
             between(row["seconds"], motion["seconds"], motion["ways"], motion["poses"]) for row in frames.rows]
    ways, poses = zip(*known)
    head, near = (head_views(camera, person, motion["head"], ways, poses, frames.size, h) for h in (args.height, 200))
    small = [[View(camera, frames.box(), 270)] * len(frames), near]
    if args.whole:
        head = [View(camera, frames.box(), args.height)] * len(frames)
    parts = [p.float() / 255 for p in frames.cut([*small, head])]
    white = torch.ones(3, device=DEVICE)

    def embed(picture, box):
        x0, y0, x1, y1 = box
        crop = torch.nn.functional.interpolate(picture[y0:y1, x0:x1].permute(2, 0, 1)[None], size=(160, 160), mode="area")
        return model((crop.clamp(0, 1) * 255 - 127.5) / 128)

    truths, boxes = [], []
    for target in parts[2]:
        truth = target[..., :3] + 1 - target[..., 3:]
        marks = None if args.whole else faces.find(to_bytes(truth.cpu().numpy()))
        box = None
        if marks is not None:  # a square around the face
            low, high = marks.min(0), marks.max(0)
            middle, half = (low + high) / 2, (high - low).max() * 0.65
            box = [int(v) for v in (*np.maximum(middle - half, 0), *np.minimum(middle + half, [head[0].width, head[0].height]))]
        truths.append(truth)
        boxes.append(box)
    rows, columns = [], [[label(to_image(t), "video") for t in truths]]
    for item in args.splats:
        name, _, path = item.partition("=")
        splat, column = load_ply(path), []
        for i, truth in enumerate(truths):
            way, pose = ways[i], poses[i]
            pose, _ = align(splat, person, way, pose, [(v[i], p[i]) for v, p in zip(small, parts)], blurs=(0.025, 0))
            other = int(args.whole)  # the finest pictures of both the body and the head
            pose, _ = align(splat, person, way, pose, [(small[other][i], parts[other][i]), (head[i], parts[2][i])], blurs=(0,))
            with torch.no_grad():
                drawn = averaged(head[i].wider(0, 0, args.finer).draw(splat, person, way, pose, white)[0].clamp(0, 1), args.finer)
                group = group_of(way[0].item() + torch.rad2deg(pose[8]).item(), way[1].item())
                likeness = None
                if boxes[i] and group == "front":
                    likeness = torch.nn.functional.cosine_similarity(embed(truth, boxes[i]), embed(drawn, boxes[i])).item()
                rows.append({"name": name, "group": group, "likeness": likeness,
                             "psnr": -10 * torch.log10(((drawn - truth) ** 2).mean()).item(), "lpips": perceptual(drawn, truth)})
            column.append(label(to_image(drawn), name))
        columns.append(column)
    print(table(rows))
    width, height = columns[0][0].size
    sheet = Image.new("RGB", (width * len(columns), height * len(truths)), "white")
    for x, column in enumerate(columns):
        for y, tile in enumerate(column):
            sheet.paste(tile, (width * x, height * y))
    sheet.thumbnail((6000, 12000))
    sheet.save(args.picture, quality=90)


if __name__ == "__main__":
    main()
