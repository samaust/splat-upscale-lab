"""Take the front, right side, back and left side of a person out of a video in which they turn around.

    python tools/turned_pictures.py MOTION.json FRAMES OUT_DIR

MOTION.json comes from tools/fit_video.py and says how far the person has turned in each frame of FRAMES. OUT_DIR gets
000.png, 090.png, 180.png and 270.png for methods/multi_orbit/make_clips.py: 3 wide by 4 high, all with the same scale,
with a transparent background and the axis of the body in the middle. A person whom the video cuts off, for example at
the hips, stands free like a bust. With --at-edge the picture ends there too, but then the model may add legs, and
others in each clip.

Also writes transforms_references.json with the same four frames and their cameras, for tools/align_splat.py, and
height.txt, how much of the person is visible, in metres.
"""
import argparse
import json
import math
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


def window(boxes, columns, picture_height, fill=0.88, at_edge=False):
    """Width and height of the cut and its top. The same for all pictures, so that the person keeps their size."""
    top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
    half = max(max(c - b[0], b[2] - c) for b, c in zip(boxes, columns))
    height = max((bottom - top) / fill, 2 * half / fill * 4 / 3)
    upper = bottom - height if at_edge and bottom >= picture_height - 2 else (top + bottom - height) / 2
    return round(height * 3 / 4 / 2) * 2, round(height), round(upper)


def camera_of(motion, way, pose):
    """World to camera for the person as in the first frame, 4 x 4: the camera has moved, not the person."""
    camera, person = motion["camera"], motion["person"]
    turned, shift = person.movement(way, pose)
    axis, first, moved = person.axis.cpu().numpy(), np.eye(4), np.eye(4)
    first[:3, :3], first[:3, 3] = camera["rotation"], camera["shift"]
    moved[:3, :3], moved[:3, 3] = turned.as_matrix(), axis + shift - turned.as_matrix() @ axis
    return first @ moved


def write_references(motion, pictures, places, out, size=1024):
    """The whole frames, on a square so that the middle of the lens stays in the middle, and their cameras."""
    camera, frames = motion["camera"], []
    side = max(camera["size"])
    for angle, picture, (way, pose) in zip(WANTED, pictures, places):
        square = Image.new("RGBA", (side, side))
        square.paste(Image.fromarray(picture, "RGBA"), ((side - picture.shape[1]) // 2, (side - picture.shape[0]) // 2))
        path = f"references/{angle:03d}.png"
        (out / "references").mkdir(exist_ok=True)
        square.convert("RGBa").resize((size, size), Image.BOX).convert("RGBA").save(out / path)
        c2w = np.linalg.inv(camera_of(motion, way, pose)) @ np.diag([1.0, -1, -1, 1])
        frames.append({"file_path": path, "transform_matrix": c2w.tolist()})
    info = {"camera_angle_x": 2 * math.atan(side / 2 / camera["focal"]), "w": size, "h": size, "frames": frames}
    (out / "transforms_references.json").write_text(json.dumps(info, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motion")
    parser.add_argument("frames")
    parser.add_argument("out_dir")
    parser.add_argument("--at-edge", action="store_true", help="end the picture where the video cuts the person off")
    args = parser.parse_args(argv)
    motion, out = load_motion(args.motion), Path(args.out_dir)
    files = {row["file"]: i for i, row in enumerate(motion["frames"])}
    frames = Frames(args.frames, False)
    rows = [files[row["file"]] for row in frames.rows]
    ways, poses = motion["ways"][rows], motion["poses"][rows]
    # The turn alone is only roughly right, the rest of it is in the pose.
    chosen = nearest(torch.stack([motion["person"].settle(way, pose)[0] for way, pose in zip(ways, poses)]))
    for angle, (i, off) in zip(WANTED, chosen):
        print(f"{angle} degrees: {frames.rows[i]['file']}, {off:.1f} degrees off")
    if max(off for _, off in chosen) > 15:
        raise SystemExit("The video does not show the person from all four sides")
    pictures = [frames.read(i) for i, _ in chosen]
    boxes = [(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) for ys, xs in (np.nonzero(p[..., 3] > 127) for p in pictures)]
    columns = [axis_column(motion, ways[i], poses[i]) for i, _ in chosen]
    width, height, top = window(boxes, columns, frames.size[1], at_edge=args.at_edge)
    out.mkdir(parents=True, exist_ok=True)
    for angle, picture, column in zip(WANTED, pictures, columns):
        left = round(column) - width // 2
        Image.fromarray(picture, "RGBA").crop((left, top, left + width, top + height)).save(out / f"{angle:03d}.png")
    write_references(motion, pictures, [(ways[i], poses[i]) for i, _ in chosen], out)
    first = chosen[0][0]
    depth = (camera_of(motion, ways[first], poses[first]) @ [*motion["person"].axis.tolist(), 1])[2]
    visible = (boxes[0][3] - boxes[0][1]) / motion["camera"]["focal"] * depth
    (out / "height.txt").write_text(f"{visible:.3f}\n")
    print(f"{width} x {height} pixels, {visible:.2f} m of the person are visible, in {out}")


if __name__ == "__main__":
    main()
