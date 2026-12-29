"""Turn a set of photos with known cameras into what the methods that need the original photos can read.

    python tools/photo_set.py make DATA OUT_DIR --set mixed --size 256
    python tools/photo_set.py add OUT_DIR ENLARGED NAME

Upscalers such as SwinIR learned from photos reduced with bicubic interpolation, and tests of upscaling do the same, so
that is the default. On photos reduced by averaging (--shrink average), SwinIR draws dark lines around the subject.

`make` reduces the photos and writes, in OUT_DIR:
  frames/, transforms_frames.json, video.mkv   like orbit_frames.py, for upscalers and for refine_splat.py
  colmap/images, colmap/sparse/0               on white, with the same starting points as fit_splat.py uses,
                                               for programs made from the original 3DGS code
  true/                                        the photos at full size on white: what a perfect upscaler would give
`add` puts enlarged versions of the frames next to them, as colmap/images_NAME.

The original 3DGS code keeps every eighth photo for its own test, and some programs need such photos to run at all.
So every eighth picture here is an extra copy of the next one, and no photo is lost.
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

HOLD = 8


def place(i):
    """The number of photo i among the pictures, counting the copies at 0, 8, 16, ..."""
    return i + i // (HOLD - 1) + 1


def spread(paths, folder):
    """Copies the pictures into a folder, each at its place and with the extra copies in between."""
    folder.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(paths):
        shutil.copyfile(path, folder / f"{place(i):04d}.png")
        if i % (HOLD - 1) == 0:
            shutil.copyfile(path, folder / f"{place(i) - 1:04d}.png")


def quaternion(R):
    """(w, x, y, z) of a rotation matrix, by way of the largest part so that nothing is divided by zero."""
    xx, yy, zz = np.diag(R)
    squares = np.array([1 + xx + yy + zz, 1 + xx - yy - zz, 1 - xx + yy - zz, 1 - xx - yy + zz]) / 4
    products = np.array([
        [0, R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        [R[2, 1] - R[1, 2], 0, R[0, 1] + R[1, 0], R[0, 2] + R[2, 0]],
        [R[0, 2] - R[2, 0], R[0, 1] + R[1, 0], 0, R[1, 2] + R[2, 1]],
        [R[1, 0] - R[0, 1], R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], 0],
    ]) / 4
    largest = squares.argmax()
    q = products[largest] / math.sqrt(squares[largest])
    q[largest] = math.sqrt(squares[largest])
    return q if q[0] >= 0 else -q


def write_sparse(folder, views, points):
    """Cameras, their places and the starting points, in COLMAP's text format plus the .ply that 3DGS wants."""
    from plyfile import PlyData, PlyElement

    folder.mkdir(parents=True, exist_ok=True)
    size, cameras, images = views["size"], [], []
    for i, (viewmat, K) in enumerate(zip(views["viewmats"].cpu().double().numpy(), views["Ks"].cpu().double().numpy())):
        cameras.append(f"{i + 1} PINHOLE {size} {size} {K[0, 0]:.10g} {K[1, 1]:.10g} {K[0, 2]:.10g} {K[1, 2]:.10g}")
        pose = " ".join(repr(float(v)) for v in (*quaternion(viewmat[:3, :3]), *viewmat[:3, 3]))
        for number in ([place(i) - 1] if i % (HOLD - 1) == 0 else []) + [place(i)]:
            images += [f"{number + 1} {pose} {i + 1} {number:04d}.png", ""]
    (folder / "cameras.txt").write_text("\n".join(cameras) + "\n")
    (folder / "images.txt").write_text("\n".join(images) + "\n")
    data = np.empty(len(points), dtype=[(n, "f4") for n in ("x", "y", "z", "nx", "ny", "nz")]
                    + [(n, "u1") for n in ("red", "green", "blue")])
    for axis, values in zip("xyz", points.cpu().numpy().T):
        data[axis], data[f"n{axis}"] = values, 0
    for colour in ("red", "green", "blue"):
        data[colour] = 128
    PlyData([PlyElement.describe(data, "vertex")]).write(str(folder / "points3D.ply"))


def shrink(path, size):
    """Premultiplied colours and alpha of a picture, reduced with bicubic interpolation. Values can be a bit out of range."""
    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255
    bands = [*np.moveaxis(rgba[..., :3] * rgba[..., 3:], -1, 0), rgba[..., 3]]
    small = np.stack([np.asarray(Image.fromarray(b).resize((size, size), Image.BICUBIC)) for b in bands], axis=-1)
    return small[..., :3], small[..., 3:]


def make(data, out_dir, name, size, points=10_000, average=False, every=1):
    import imageio_ffmpeg
    from fit_splat import starting_points
    from splats import load_views

    out_dir = Path(out_dir)
    views = load_views(data, name, size)
    info = json.loads((Path(data) / f"transforms_{name}.json").read_text())
    info["frames"] = info["frames"][::every]
    views = {**views, **{k: views[k][::every] for k in ("color", "alpha", "viewmats", "Ks")}}
    if len({f.get("camera_angle_x", info["camera_angle_x"]) for f in info["frames"]}) > 1:
        raise ValueError("The photos must all have the same zoom")
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    (out_dir / "on_white").mkdir(exist_ok=True)
    (out_dir / "true").mkdir(exist_ok=True)
    video = imageio_ffmpeg.write_frames(str(out_dir / "video.mkv"), (size, size), fps=25, codec="ffv1", quality=None,
                                        pix_fmt_out="bgr0", macro_block_size=1)
    video.send(None)
    frames = []
    for i, (color, alpha) in enumerate(zip(views["color"].cpu().numpy(), views["alpha"].cpu().numpy())):
        if not average:
            color, alpha = shrink(Path(data) / info["frames"][i]["file_path"], size)
        rgba = np.concatenate([color / np.maximum(alpha, 1e-6), alpha], axis=-1)
        Image.fromarray((rgba.clip(0, 1) * 255).round().astype(np.uint8), "RGBA").save(out_dir / f"frames/{i:04d}.png")
        white = np.ascontiguousarray(((color + 1 - alpha).clip(0, 1) * 255).round().astype(np.uint8))
        Image.fromarray(white).save(out_dir / f"on_white/{i:04d}.png")
        video.send(white)
        photo = Image.open(Path(data) / info["frames"][i]["file_path"]).convert("RGBA")
        Image.alpha_composite(Image.new("RGBA", photo.size, "white"), photo).convert("RGB").save(out_dir / f"true/{i:04d}.png")
        frames.append({"file_path": f"frames/{i:04d}.png", "transform_matrix": info["frames"][i]["transform_matrix"]})
    video.close()
    (out_dir / "transforms_frames.json").write_text(
        json.dumps({"camera_angle_x": info["camera_angle_x"], "w": size, "h": size, "frames": frames}, indent=1))
    spread(sorted((out_dir / "on_white").glob("*.png")), out_dir / "colmap/images")
    write_sparse(out_dir / "colmap/sparse/0", views, starting_points(views, points, close_ups=True))
    return len(frames)


def add(out_dir, enlarged, name):
    out_dir = Path(out_dir)
    paths, wanted = sorted(Path(enlarged).glob("*.png")), len(list((out_dir / "frames").glob("*.png")))
    if len(paths) != wanted:
        raise ValueError(f"{len(paths)} pictures in {enlarged}, expected {wanted}")
    spread(paths, out_dir / f"colmap/images_{name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("make")
    command.add_argument("data", help="folder made by data/rocketbox/render.py")
    command.add_argument("out_dir")
    command.add_argument("--set", default="mixed")
    command.add_argument("--size", type=int, default=256)
    command.add_argument("--shrink", choices=["bicubic", "average"], default="bicubic", help="how to reduce the photos")
    command.add_argument("--every", type=int, default=1, help="5 takes only every fifth photo")
    command = commands.add_parser("add")
    command.add_argument("out_dir", help="folder made by `make`")
    command.add_argument("enlarged", help="folder with one larger PNG for each frame, in the same order")
    command.add_argument("name")
    args = parser.parse_args(argv)
    if args.command == "make":
        print(f"{make(args.data, args.out_dir, args.set, args.size, average=args.shrink == 'average', every=args.every)} photos in {args.out_dir}")
    else:
        add(args.out_dir, args.enlarged, args.name)


if __name__ == "__main__":
    main()
