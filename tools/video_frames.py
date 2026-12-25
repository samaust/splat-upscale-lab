"""Take frames all along a video of a person who turns around, for tools/fit_video.py.

    python tools/video_frames.py video.mp4 OUT_DIR --first 0 --keep 54 266

Out of every few frames this saves the sharpest, in full size. Frames in which the eyes are more closed than usual
are left out. The frame given with --first comes first; it must be the one the start splat was made from. Frames
given with --keep, and the frames right beside them, are not used for fitting. --keep-every adds more of them.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from pick_frames import eyes_open


def choose(sharpness, eyes, every, first=0, keep=(), keep_every=0, apart=4):
    """Numbers of the frames to use, starting with `first`, and of the frames to keep. Eyes are None if not seen."""
    seen = [e for e in eyes if e is not None]
    usual = np.median(seen) if seen else 0
    good = [e is None or e > 0.75 * usual for e in eyes]
    count, kept = len(sharpness), set(keep)
    best = []
    for start in range(first + every // 2 + 1, count, every):
        group = [n for n in range(start, min(start + every, count)) if good[n]]
        if group:
            best.append(max(group, key=lambda n: sharpness[n]))
    if keep_every:
        kept |= set(best[keep_every // 2::keep_every])
    used = [first] + [n for n in best if all(abs(n - k) >= apart for k in kept)]
    return used, sorted(kept)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("out_dir")
    parser.add_argument("--every", type=int, default=4)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--keep", type=int, nargs="*", default=[])
    parser.add_argument("--keep-every", type=int, default=0, metavar="N", help="also keep one in N of the chosen frames")
    args = parser.parse_args(argv)
    from locate_photos import FaceFinder

    faces, video, sharpness, eyes = FaceFinder(), cv2.VideoCapture(args.video), [], []
    rate = video.get(cv2.CAP_PROP_FPS) or 25
    while True:
        found, picture = video.read()
        if not found:
            break
        small = cv2.resize(picture, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        sharpness.append(float(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()))
        points = faces.find(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        eyes.append(None if points is None else float(eyes_open(points)))
    if not sharpness:
        raise SystemExit(f"{args.video} cannot be read")
    used, kept = choose(sharpness, eyes, args.every, args.first, args.keep, args.keep_every)
    out = Path(args.out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    wanted, rows, video = {*used, *kept}, [], cv2.VideoCapture(args.video)
    for number in range(len(sharpness)):
        video.grab()
        if number in wanted:
            picture = video.retrieve()[1]
            path = f"frames/{number:04d}.jpg"
            cv2.imwrite(str(out / path), picture, [cv2.IMWRITE_JPEG_QUALITY, 97])
            rows.append({"file": path, "frame": number, "seconds": number / rate, "kept": number in kept})
    rows.sort(key=lambda r: (r["frame"] != args.first, r["frame"]))
    (out / "frames.json").write_text(json.dumps({"size": [picture.shape[1], picture.shape[0]], "frames": rows}, indent=1))
    print(f"{len(used)} frames to fit, {len(kept)} kept for scoring: {' '.join(map(str, kept))}")


if __name__ == "__main__":
    main()
