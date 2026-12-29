"""Put the person of a video in front of a plain colour.

    work/orbit_splat/fit-venv/bin/python methods/orbit_splat/remove_background.py VIDEO.mp4 OUT.mp4
    ... OUT.webm                     with a transparent background instead
    ... OUT.mp4 --masks masks.hdf5   with outlines that exist already, like those of the People-Snapshot dataset

Without --masks it finds the outlines with BiRefNet, like cut_out.py. Run it in the environment of
methods/orbit_splat/setup.sh. Needs ffmpeg, and h5py for --masks. The scripts for real people do not need this:
they cut the person out themselves.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multi_orbit"))
from find_cameras import without_background  # noqa: E402


def outlines_from(path):
    import h5py

    masks = h5py.File(path, "r")["masks"]

    def outline(number, picture):
        mask = (np.asarray(masks[number]) > 0).astype(np.uint8) * 255
        if mask.shape != picture.shape[:2]:
            raise SystemExit(f"The masks have {mask.shape[::-1]} pixels, the video {picture.shape[1::-1]}")
        return cv2.GaussianBlur(mask, (3, 3), 0)  # they have hard edges

    return outline, len(masks)


def outlines_found():
    from actionmeshv2.video import BiRefNetRemover
    from PIL import Image

    remover = BiRefNetRemover("cuda", "VAST-AI/TripoSplat")

    def outline(number, picture):
        return np.asarray(remover(Image.fromarray(picture[..., ::-1])).getchannel("A"))

    return outline, None


def cut_free(picture, mask, colour=None, trim=1):
    """The person on a plain colour (blue, green, red), or with the outline as a fourth channel."""
    if trim:  # the outermost pixels have the most of the background in them
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * trim + 1,) * 2))
    alone = without_background(picture, mask)
    if colour is None:
        return np.dstack([alone, mask])
    share = mask[..., None].astype(np.float32) / 255
    return (alone * share + np.float32(colour) * (1 - share)).round().astype(np.uint8)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("output")
    parser.add_argument("--masks", help="HDF5 file with `masks`, one per frame, 0 for the background")
    parser.add_argument("--colour", type=int, nargs=3, default=(128, 128, 128), metavar=("RED", "GREEN", "BLUE"))
    parser.add_argument("--trim", type=int, default=1, help="pixels to take off all around the person")
    args = parser.parse_args(argv)
    clear = Path(args.output).suffix == ".webm"
    video = cv2.VideoCapture(args.video)
    width, height = (int(video.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    if not width:
        raise SystemExit(f"{args.video} cannot be read")
    outline, count = outlines_from(args.masks) if args.masks else outlines_found()
    codec = ["libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "24"] if clear else ["libx264", "-pix_fmt", "yuv420p", "-crf", "14"]
    writer = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra" if clear else "bgr24", "-s", f"{width}x{height}",
         "-r", str(video.get(cv2.CAP_PROP_FPS) or 25), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", *codec, args.output],
        stdin=subprocess.PIPE)
    number = 0
    while count is None or number < count:
        found, picture = video.read()
        if not found:
            break
        writer.stdin.write(cut_free(picture, outline(number, picture), None if clear else args.colour[::-1], args.trim).tobytes())
        number += 1
    writer.stdin.close()
    if writer.wait():
        raise SystemExit("ffmpeg could not write the video")
    print(f"{number} frames without their background in {args.output}")


if __name__ == "__main__":
    main()
