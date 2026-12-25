"""Outline of the person in each frame of a folder from tools/video_frames.py, as masks/*.png.

    work/orbit_splat/fit-venv/bin/python methods/orbit_splat/cut_out.py FRAMES_DIR

Uses the BiRefNet that ActionMeshV2 uses. Run it in the environment of methods/orbit_splat/setup.sh.
"""
import json
import sys
from pathlib import Path

from actionmeshv2.video import BiRefNetRemover
from PIL import Image


def main():
    folder = Path(sys.argv[1])
    (folder / "masks").mkdir(exist_ok=True)
    remover = BiRefNetRemover("cuda", "VAST-AI/TripoSplat")
    rows = json.loads((folder / "frames.json").read_text())["frames"]
    for row in rows:
        path = folder / row["file"]
        remover(Image.open(path)).getchannel("A").save(folder / "masks" / f"{path.stem}.png")
    print(f"{len(rows)} outlines in {folder / 'masks'}")


if __name__ == "__main__":
    main()
