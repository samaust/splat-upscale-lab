"""Side-by-side turntable video of several splats: the full subject on top, the head below.

    python tools/turntable.py DATA OUT.mp4 low=low.ply upscaled=up.ply

DATA is a rendered test set; its cameras decide the framing. Needs `pip install imageio-ffmpeg`.
"""
import argparse
import json
import math
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from compare_splats import label, to_image
from splats import DEVICE, load_ply, render


def framing(data, name):
    """Point the cameras of a set look at, their distance, and their field of view."""
    info = json.loads((Path(data) / f"transforms_{name}.json").read_text())
    c2w = np.array([f["transform_matrix"] for f in info["frames"]])
    origins, axes = c2w[:, :3, 3], -c2w[:, :3, 2]
    project = np.eye(3) - axes[:, :, None] * axes[:, None, :]
    center = np.linalg.solve(project.sum(0), (project @ origins[:, :, None]).sum(0))[:, 0]
    return center, np.linalg.norm(origins - center, axis=1).mean(), info["camera_angle_x"]


def view(center, distance, turn, raised=math.radians(8)):
    """World-to-camera matrix; turn 0 faces the subject, who looks along -Y."""
    out = np.array([math.sin(turn) * math.cos(raised), -math.cos(turn) * math.cos(raised), math.sin(raised)])
    forward = -out
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = -rotation @ (center + out * distance)
    return torch.tensor(matrix, dtype=torch.float32, device=DEVICE)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("output")
    parser.add_argument("splats", nargs="+", metavar="NAME=PLY")
    parser.add_argument("--size", type=int, default=440)
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()
    splats = {n: load_ply(p) for n, _, p in (s.partition("=") for s in args.splats)}
    shots = [(framing(args.data, "train"), 1.25), (framing(args.data, "face"), 1.0)]
    white, size = torch.ones(3, device=DEVICE), args.size
    writer = None
    for i in range(args.frames):
        turn = 2 * math.pi * i / args.frames
        rows = []
        for r, ((center, distance, fov), zoom) in enumerate(shots):
            focal = 2 * size / 2 / math.tan(fov / 2) * zoom  # drawn at twice the size, then reduced
            K = torch.tensor([[focal, 0, size], [0, focal, size], [0, 0, 1]], device=DEVICE)
            cells = []
            for name, splat in splats.items():
                cell = to_image(render(splat, view(center, distance, turn), K, 2 * size, white)[0]).resize((size, size))
                cells.append(np.asarray(label(cell, name) if r == 0 else cell))
            rows.append(np.concatenate(cells, axis=1))
        frame = np.concatenate(rows, axis=0)
        if writer is None:
            writer = imageio_ffmpeg.write_frames(args.output, frame.shape[1::-1], fps=args.fps, quality=None,
                                                 macro_block_size=8, output_params=["-crf", "24", "-movflags", "+faststart"])
            writer.send(None)
        writer.send(np.ascontiguousarray(frame))
    writer.close()


if __name__ == "__main__":
    main()
