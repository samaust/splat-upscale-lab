"""Enlarge the frames of an orbit with plain bicubic resizing, as a comparison without AI."""
import argparse
from pathlib import Path

from PIL import Image


def enlarge(orbit, out_dir, size):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted((Path(orbit) / "frames").glob("*.png")):
        picture = Image.open(path).convert("RGBA")
        on_white = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")
        on_white.resize((size, size), Image.BICUBIC).save(out_dir / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit", help="folder made by orbit_frames.py")
    parser.add_argument("out_dir")
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    enlarge(args.orbit, args.out_dir, args.size)


if __name__ == "__main__":
    main()
