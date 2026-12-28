"""Take the front, right side, back and left side of a person out of a video in which they turn around.

    python tools/turned_pictures.py MOTION.json FRAMES OUT_DIR

MOTION.json comes from tools/fit_video.py and says how far the person has turned in each frame of FRAMES. OUT_DIR gets
000.png, 090.png, 180.png and 270.png for methods/multi_orbit/make_clips.py: 3 wide by 4 high, all with the same scale,
with a transparent background and the axis of the body in the middle. Where the video cuts the person off, for example
at the hips, the picture ends too.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from splats import DEVICE
from turning import Frames, load_motion

WANTED = (0, 90, 180, 270)


def nearest(ways, wanted=WANTED):
    """The frame whose body turned nearest to each angle, and how far off it is. Kept frames are not in `ways`."""
    turns = ways[:, 0].cpu().numpy()
    found = []
    for angle in wanted:
        away = np.abs((turns - angle + 180) % 360 - 180)
        found.append((int(away.argmin()), float(away.min())))
    return found


def axis_column(motion, way, pose):
    """The column of the picture in which the axis of the body stands."""
    camera, person = motion["camera"], motion["person"]
    R, shift = (torch.tensor(camera[k], dtype=torch.float32, device=DEVICE) for k in ("rotation", "shift"))
    still = torch.tensor([[1.0, 0, 0, 0]], device=DEVICE)
    x, _, z = (R @ person.move(way, pose, person.axis[None], still)[0][0] + shift).tolist()
    return x / z * camera["focal"] + camera["size"][0] / 2


def window(boxes, columns, picture_height, fill=0.94):
    """Width and height of the cut and its top. The same for all pictures, so that the person keeps their size."""
    top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
    half = max(max(c - b[0], b[2] - c) for b, c in zip(boxes, columns))
    height = max((bottom - top) / fill, 2 * half / fill * 4 / 3)
    cut_off = bottom >= picture_height - 2
    # Someone who is cut off stays at the lower edge, someone who is not stands in the middle.
    upper = bottom - height if cut_off else (top + bottom - height) / 2
    return round(height * 3 / 4 / 2) * 2, round(height), round(upper)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motion")
    parser.add_argument("frames")
    parser.add_argument("out_dir")
    args = parser.parse_args(argv)
    motion, out = load_motion(args.motion), Path(args.out_dir)
    files = {row["file"]: i for i, row in enumerate(motion["frames"])}
    frames = Frames(args.frames, False)
    rows = [files[row["file"]] for row in frames.rows]
    ways, poses = motion["ways"][rows], motion["poses"][rows]
    chosen = nearest(ways)
    for angle, (i, off) in zip(WANTED, chosen):
        print(f"{angle} degrees: {frames.rows[i]['file']}, {off:.1f} degrees off")
    if max(off for _, off in chosen) > 15:
        raise SystemExit("The video does not show the person from all four sides")
    pictures = [frames.read(i) for i, _ in chosen]
    boxes = [(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) for ys, xs in (np.nonzero(p[..., 3] > 127) for p in pictures)]
    columns = [axis_column(motion, ways[i], poses[i]) for i, _ in chosen]
    width, height, top = window(boxes, columns, frames.size[1])
    out.mkdir(parents=True, exist_ok=True)
    for angle, picture, column in zip(WANTED, pictures, columns):
        left = round(column) - width // 2
        Image.fromarray(picture, "RGBA").crop((left, top, left + width, top + height)).save(out / f"{angle:03d}.png")
    print(f"{width} x {height} pixels, in {out}")


if __name__ == "__main__":
    main()
