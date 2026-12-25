"""Draw a splat from beside a photo's camera, as a guide for an AI that sharpens the picture.

    python tools/side_views.py face.ply DATA/closeup OUT_DIR --turn -45 0 --turn 45 0

The cameras circle the point DISTANCE metres in front of the photo's camera, so their positions are
known exactly. That is the reason for sharpening a drawing of the splat instead of asking the AI for
a new angle. Writes OUT_DIR/frames and OUT_DIR/transforms_frames.json, like orbit_frames.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from orbit_frames import film
from splats import load_ply


def turned(camera, turn, tilt, distance):
    """An upright camera-to-world matrix (OpenGL, Z up), moved around the point the first one looks at."""
    center = camera[:3, 3] - camera[:3, 2] * distance
    side, height = np.arctan2(camera[1, 2], camera[0, 2]) + np.radians(turn), np.arcsin(camera[2, 2]) + np.radians(tilt)
    out = np.array([np.cos(side) * np.cos(height), np.sin(side) * np.cos(height), np.sin(height)])
    right = np.cross([0, 0, 1], out)
    right /= np.linalg.norm(right)
    matrix = np.eye(4)
    matrix[:3] = np.stack([right, np.cross(out, right), out, center + out * distance], axis=1)
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splat")
    parser.add_argument("photos", help="set with the real photo, e.g. DATA/closeup")
    parser.add_argument("out_dir")
    parser.add_argument("--photo", type=int, default=0, help="which photo of the set (default: the first)")
    parser.add_argument("--turn", type=float, nargs=2, action="append", required=True, metavar=("DEGREES", "TILT"),
                        help="how far around and up to move; repeat for each view")
    parser.add_argument("--distance", type=float, default=1.7, help="from the camera to the face, in metres")
    args = parser.parse_args()
    photos = Path(args.photos)
    info = json.loads((photos.parent / f"transforms_{photos.name}.json").read_text())
    photo = info["frames"][args.photo]
    camera = np.array(photo["transform_matrix"])
    film(load_ply(args.splat), args.out_dir, [turned(camera, *t, args.distance) for t in args.turn],
         photo.get("camera_angle_x", info["camera_angle_x"]), info["w"])


if __name__ == "__main__":
    main()
