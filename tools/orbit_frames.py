"""Film a splat from cameras that circle it, as input for a video upscaler.

Writes to OUT_DIR:
  frames/*.png            RGBA pictures
  transforms_frames.json  their cameras, in the same form as the rendered test sets
  video.mkv               the same pictures on white, without compression loss

Without --look-at, the whole splat is framed. Use --look-at X Y Z --radius R for a close-up.
"""
import argparse
import json
import math
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image
from splats import DEVICE, load_ply, render


def framing(splat):
    """Center and radius of the visible part, ignoring the outermost stray Gaussians."""
    points = splat["means"][torch.sigmoid(splat["opacities"]) > 0.1]
    low, high = (torch.tensor([p.quantile(q).item() for p in points.cpu().T]) for q in (0.001, 0.999))
    return ((low + high) / 2).numpy(), (high - low).norm().item() / 2


def orbit(center, distance, frames, turns, low, high):
    """Camera-to-world matrices (OpenGL) for a slow spiral that rises from `low` to `high` degrees."""
    cameras = []
    for i in range(frames):
        turn = 2 * math.pi * turns * i / frames
        raised = math.radians(low + (high - low) * i / max(frames - 1, 1))
        # Turn 0 faces a subject who looks along -Y, as Rocketbox characters do.
        out = np.array([math.sin(turn) * math.cos(raised), -math.cos(turn) * math.cos(raised), math.sin(raised)])
        right = np.cross(-out, [0, 0, 1])
        right /= np.linalg.norm(right)
        matrix = np.eye(4)
        matrix[:3] = np.stack([right, np.cross(right, -out), out, center + out * distance], axis=1)
        cameras.append(matrix)
    return cameras


@torch.no_grad()
def film(splat, out_dir, cameras, fov, size, fps=25):
    out_dir = Path(out_dir)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    focal = size / 2 / math.tan(fov / 2)
    K = torch.tensor([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]], device=DEVICE)
    video = imageio_ffmpeg.write_frames(str(out_dir / "video.mkv"), (size, size), fps=fps, codec="ffv1", quality=None,
                                        pix_fmt_out="bgr0", macro_block_size=1)
    video.send(None)
    frames = []
    for i, c2w in enumerate(cameras):
        w2c = np.linalg.inv(c2w @ np.diag([1.0, -1.0, -1.0, 1.0]))
        viewmat = torch.tensor(w2c, dtype=torch.float32, device=DEVICE)
        color, alpha, _ = render(splat, viewmat, K, size, torch.zeros(3, device=DEVICE))
        alpha = alpha.clamp(0, 1)
        color = torch.minimum(color.clamp_min(0), alpha)
        rgba = torch.cat([color / alpha.clamp_min(1e-6), alpha], dim=-1)
        path = f"frames/{i:04d}.png"
        Image.fromarray((rgba * 255).round().byte().cpu().numpy(), "RGBA").save(out_dir / path)
        video.send(np.ascontiguousarray(((color + 1 - alpha) * 255).round().byte().cpu().numpy()))
        frames.append({"file_path": path, "transform_matrix": c2w.tolist()})
    video.close()
    info = {"camera_angle_x": fov, "w": size, "h": size, "frames": frames}
    (out_dir / "transforms_frames.json").write_text(json.dumps(info, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splat")
    parser.add_argument("out_dir")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--frames", type=int, default=121)
    parser.add_argument("--turns", type=float, default=2)
    parser.add_argument("--elevation", type=float, nargs=2, default=(-15, 45), metavar=("LOW", "HIGH"))
    parser.add_argument("--fov", type=float, default=30)
    parser.add_argument("--look-at", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--radius", type=float, help="size of the area to frame around --look-at")
    args = parser.parse_args()
    if (args.look_at is None) != (args.radius is None):
        parser.error("--look-at and --radius go together")
    splat = load_ply(args.splat)
    center, radius = (np.array(args.look_at), args.radius) if args.look_at else framing(splat)
    fov = math.radians(args.fov)
    film(splat, args.out_dir, orbit(center, radius / math.sin(fov / 2) * 1.02, args.frames, args.turns, *args.elevation),
         fov, args.size)


if __name__ == "__main__":
    main()
