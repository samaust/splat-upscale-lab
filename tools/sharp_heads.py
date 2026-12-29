"""Enlarge the head in the frames of a video with an AI upscaler, for tools/fit_video.py --sharp-heads.

For someone who is visible from head to toe, the face is often less than 100 pixels high.

    python tools/sharp_heads.py cut VIDEO.mp4 MOTION.json FRAMES HEADS       cuts out the head: HEADS/video.mkv
    methods/video_upscale/upscale.sh HEADS HEADS/upscaled 1024
    python tools/sharp_heads.py finish HEADS HEADS/upscaled
    work/orbit_splat/fit-venv/bin/python methods/orbit_splat/cut_out.py HEADS

MOTION.json comes from an earlier fit to the same FRAMES, and tells where the head is. The upscaler never sees the
frames that are kept for scoring, nor their neighbours.

An upscaler invents detail, and may also shift colours and shapes. So `finish` corrects each picture: reduced to the
size of the video again, it must look like the video, apart from noise. What is left is the detail that the video
cannot confirm. `finish --plain` enlarges without AI, for comparison.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def squares(boxes, size, room=1.1, smooth=3.0):
    """Squares of one size that follow the head calmly. `boxes` are left, top, right, bottom in each frame."""
    boxes = np.asarray(boxes, dtype=float)
    side = min(int(np.ceil(room * (boxes[:, 2:] - boxes[:, :2]).max() / 8) * 8), *size)
    middles = (boxes[:, :2] + boxes[:, 2:]) / 2
    reach = int(3 * smooth)
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / smooth) ** 2)
    padded = np.pad(middles, ((reach, reach), (0, 0)), "edge")
    calm = np.stack([np.convolve(padded[:, k], weights / weights.sum(), "valid") for k in (0, 1)], 1)
    corners = np.clip(np.round(calm - side / 2), 0, np.array(size) - side).astype(int)
    return [[int(x), int(y), int(x + side), int(y + side)] for x, y in corners]


def like_the_video(large, small, rounds=3, noise=1.0):
    """The enlarged picture, changed as little as possible so that it looks like the small one when it is reduced.

    Differences finer than `noise` pixels of the video are ignored: they are mostly compression.
    """
    large, small = large.astype(np.float32), small.astype(np.float32)
    size, few = large.shape[1::-1], small.shape[1::-1]
    for _ in range(rounds):
        off = small - cv2.resize(large, few, interpolation=cv2.INTER_AREA)
        large += cv2.resize(cv2.GaussianBlur(off, (0, 0), noise), size, interpolation=cv2.INTER_CUBIC)
    return large.clip(0, 255).round().astype(np.uint8)


class SharpHeads:
    """The enlarged heads of a folder, cut like the views of the head in tools/turning.py."""

    def __init__(self, folder):
        self.folder = Path(folder)
        info = json.loads((self.folder / "frames.json").read_text())
        self.factor, self.rows = info["factor"], {r["frame"]: r for r in info["frames"]}

    def picture(self, number):
        """Picture and outline of the head in this frame of the video, with colours multiplied by the outline."""
        row = self.rows[number]
        picture = cv2.imread(str(self.folder / row["file"]))[..., ::-1]
        mask = cv2.imread(str(self.folder / "masks" / f"{Path(row['file']).stem}.png"), 0)
        part = np.dstack([picture, mask]).astype(np.float32) / 255
        part[..., :3] *= part[..., 3:]
        return part, row["box"]

    def cut(self, view, number, frame):
        """What `view.cut(frame)` gives, sharper where the enlarged head covers it."""
        plain = view.cut(frame)
        part, (left, top, right, _) = self.picture(number)
        across, down = view.width / (view.box[2] - view.box[0]), view.height / (view.box[3] - view.box[1])
        scale = part.shape[1] / (right - left)
        # From the middle of a pixel of the view to the frame, and on to the enlarged head.
        to = np.float32([[scale / across, 0, (0.5 / across + view.box[0] - left) * scale - 0.5],
                         [0, scale / down, (0.5 / down + view.box[1] - top) * scale - 0.5]])
        size = (view.width, view.height)
        sharp = cv2.warpAffine(part, to, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        # Nothing may stick out far from the outline in the video, and the borders of the square must not show.
        reach = max(3, round(4 * across)) // 2 * 2 + 1
        sharp *= cv2.blur(cv2.dilate(plain[..., 3], np.ones((reach, reach), np.uint8)), (3, 3))[..., None]
        inside = np.zeros(part.shape[:2], np.float32)
        edge = max(1, round(4 * scale))
        inside[edge:-edge, edge:-edge] = 1
        inside = cv2.warpAffine(cv2.blur(inside, (edge, edge)), to, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)[..., None]
        return sharp * inside + plain * (1 - inside)


def cut(args):
    import imageio_ffmpeg
    from turning import between, head_boxes, load_motion

    motion, rows = load_motion(args.motion), json.loads((Path(args.frames) / "frames.json").read_text())["frames"]
    video = cv2.VideoCapture(args.video)
    rate, count = video.get(cv2.CAP_PROP_FPS) or 25, int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    kept = [r["frame"] for r in rows if r["kept"]]
    used = [r["frame"] for r in rows if not r["kept"]]
    numbers = [n for n in sorted({*used, *range(0, count, args.every)}) if all(abs(n - k) >= 4 for k in kept)]
    places = [between(n / rate, motion["seconds"], motion["ways"], motion["poses"]) for n in numbers]
    ways, poses = zip(*places)
    size = motion["camera"]["size"]
    boxes = squares(head_boxes(motion["camera"], motion["person"], motion["head"], ways, poses, size), size)
    side = boxes[0][2] - boxes[0][0]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    film = imageio_ffmpeg.write_frames(str(out / "video.mkv"), (side, side), fps=rate, codec="ffv1", quality=None,
                                       pix_fmt_out="bgr0", macro_block_size=1)
    film.send(None)
    wanted = dict(zip(numbers, boxes))
    for number in range(numbers[-1] + 1):
        found, picture = video.read()
        if not found:
            raise SystemExit(f"{args.video} ends at frame {number}")
        if number in wanted:
            left, top, right, bottom = wanted[number]
            film.send(np.ascontiguousarray(picture[top:bottom, left:right, ::-1]))
    film.close()
    info = [{"frame": n, "box": b, "used": n in set(used)} for n, b in zip(numbers, boxes)]
    (out / "heads.json").write_text(json.dumps(info))
    print(f"{len(info)} pictures of the head, {side} x {side} pixels, in {out / 'video.mkv'}")


def finish(args):
    out = Path(args.heads)
    info = json.loads((out / "heads.json").read_text())
    pictures = [] if args.plain else sorted(Path(args.upscaled).glob("*.png"))
    if not args.plain and len(pictures) != len(info):
        raise SystemExit(f"{args.upscaled} has {len(pictures)} pictures, not {len(info)}")
    target = Path(args.output or out)
    (target / "frames").mkdir(parents=True, exist_ok=True)
    video, rows, off = cv2.VideoCapture(str(out / "video.mkv")), [], []
    for i, row in enumerate(info):
        small = video.read()[1]
        if not row["used"]:
            continue
        if args.plain:
            large = cv2.resize(small, (args.size, args.size), interpolation=cv2.INTER_CUBIC)
        else:
            large = cv2.imread(str(pictures[i]))
            off.append(np.abs(cv2.resize(large, small.shape[1::-1], interpolation=cv2.INTER_AREA).astype(float) - small).mean())
            large = like_the_video(large, small)
        path = f"frames/{row['frame']:04d}.png"
        cv2.imwrite(str(target / path), large)
        rows.append({"file": path, "frame": row["frame"], "box": row["box"]})
    factor = large.shape[1] / small.shape[1]
    (target / "frames.json").write_text(json.dumps({"size": list(large.shape[1::-1]), "factor": factor, "frames": rows}, indent=1))
    note = f", {np.mean(off):.1f} of 255 away from the video before the correction" if off else ""
    print(f"{len(rows)} heads, enlarged {factor:.2f} times{note}, in {target}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)
    one = parts.add_parser("cut")
    one.add_argument("video")
    one.add_argument("motion")
    one.add_argument("frames")
    one.add_argument("output")
    one.add_argument("--every", type=int, default=2, help="frames for the upscaler to see, beside those that are used")
    two = parts.add_parser("finish")
    two.add_argument("heads")
    two.add_argument("upscaled", nargs="?")
    two.add_argument("--plain", action="store_true", help="enlarge without AI")
    two.add_argument("--size", type=int, default=1024, help="with --plain: pixels of the enlarged square")
    two.add_argument("--output", help="another folder for the result")
    args = parser.parse_args(argv)
    if args.part == "finish" and not (args.plain or args.upscaled):
        parser.error("finish needs the folder of the upscaled pictures, or --plain")
    (cut if args.part == "cut" else finish)(args)


if __name__ == "__main__":
    main()
