"""Take photos of a turning person out of a video, at chosen turns of the head.

    python tools/pick_frames.py video.mp4 OUT_DIR --turns 0 -40 40

For each turn, in degrees, this saves the sharpest frame with open eyes that is close to it. 0 is the face
from the front, and with a positive turn the nose points to the right of the picture. The same turn given twice comes from two moments at least 2 seconds apart. The pictures are saved in
full size, as PNG, with their exact turns in frames.json.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

APART = 2.0  # seconds between two pictures of the same turn
SEPARATE = 0.15  # and between any two


def head_turn(points):
    """Degrees that the head is turned, from landmarks with depth: cheeks 234 and 454."""
    across = points[454] - points[234]
    return math.degrees(math.atan2(across[2], across[0]))


def eyes_open(points):
    """Height of the eyes relative to the face."""
    pairs = ((159, 145), (386, 374))
    return np.mean([np.linalg.norm(points[a] - points[b]) for a, b in pairs]) / np.linalg.norm(points[10] - points[152])


def choose(rows, turns, tolerance=4.0):
    """Index into `rows` for each turn. Rows hold seconds, turn, eyes and sharpness."""
    rows = [dict(row, index=i) for i, row in enumerate(rows)]
    usual = np.median([row["eyes"] for row in rows])
    picked = []
    for turn in turns:
        free = [row for row in rows if row["eyes"] > 0.75 * usual and abs(row["turn"] - turn) <= tolerance
                and all(abs(row["seconds"] - other["seconds"]) >= (APART if t == turn else SEPARATE) for t, other in picked)]
        if not free:
            raise SystemExit(f"No frame with open eyes shows the head at {turn:g} degrees")
        # Being 1 degree nearer is worth 5 % of sharpness.
        picked.append((turn, max(free, key=lambda r: math.log(r["sharpness"] + 1e-9) - 0.05 * abs(r["turn"] - turn))))
    return [row["index"] for _, row in picked]


def look_at_frames(path, every=2):
    """Seconds, head turn, eyes and sharpness of the frames with a face."""
    from locate_photos import FaceFinder

    faces, video, rows, number = FaceFinder(), cv2.VideoCapture(str(path)), [], -1
    rate = video.get(cv2.CAP_PROP_FPS) or 25
    while True:
        if not video.grab():
            break
        number += 1
        if number % every:
            continue
        picture = cv2.cvtColor(video.retrieve()[1], cv2.COLOR_BGR2RGB)
        points = faces.find(picture, depth=True)
        if points is None:
            continue
        (left, top), (right, bottom) = points[:, :2].min(0).clip(0).astype(int), points[:, :2].max(0).clip(0).astype(int) + 1
        face = cv2.cvtColor(picture[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
        rows.append({"frame": number, "seconds": number / rate, "turn": head_turn(points), "eyes": float(eyes_open(points[:, :2])),
                     "sharpness": float(cv2.Laplacian(face, cv2.CV_64F).var()), "face_height": int(bottom - top)})
    return rows


def read_frame(path, number):
    video = cv2.VideoCapture(str(path))
    for _ in range(number + 1):  # jumping straight to a frame is not exact for every video
        if not video.grab():
            raise SystemExit(f"{path} has no frame {number}")
    return cv2.cvtColor(video.retrieve()[1], cv2.COLOR_BGR2RGB)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("out_dir")
    parser.add_argument("--turns", type=float, nargs="+", default=[0, -40, 40], metavar="DEGREES")
    args = parser.parse_args(argv)
    rows = look_at_frames(args.video)
    if not rows:
        raise SystemExit("No face found in the video")
    print(f"Face in {len(rows)} frames, turned {min(r['turn'] for r in rows):.0f} to {max(r['turn'] for r in rows):.0f} degrees")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chosen = []
    for i, index in enumerate(choose(rows, args.turns)):
        row = dict(rows[index], file=f"photo_{i}.png")
        Image.fromarray(read_frame(args.video, row["frame"])).save(out / row["file"])
        print(f"{row['file']}: frame {row['frame']}, {row['turn']:+.0f} degrees, face {row['face_height']} px high")
        chosen.append(row)
    (out / "frames.json").write_text(json.dumps(chosen, indent=1))


if __name__ == "__main__":
    main()
