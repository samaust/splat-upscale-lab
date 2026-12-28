"""Place the vertical clips by comparing them with a splat of the orbit, when COLMAP cannot.

    python methods/multi_orbit/find_cameras.py CLIPS_DIR VIEWS --only orbit
    python tools/fit_clips.py VIEWS orbit.ply
    python methods/multi_orbit/place_clips.py CLIPS_DIR VIEWS orbit.ply

Each clip starts from a known camera of the orbit. Its frames are followed one after the other along the planned path,
and each is moved until the splat looks like it. This is less exact than COLMAP, most of all straight above and far
below, which the orbit does not show. Frames that do not fit are left out. VIEWS then holds all clips.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "tools"), str(Path(__file__).parent)]
from clip_paths import CLIPS, apart, frame_at, planned  # noqa: E402
from find_cameras import read_frames, report, seen_from, write_views  # noqa: E402
from splats import DEVICE, load_ply  # noqa: E402
from turning import Person, View, align  # noqa: E402


def known_cameras(rows, views_dir):
    """The cameras of the orbit that find_cameras.py found, as {row number: (world to camera, focal length)}."""
    info = json.loads((Path(views_dir) / "transforms_clips.json").read_text())
    number = {(row["clip"], row["frame"]): i for i, row in enumerate(rows)}
    placed = {}
    for f in info["frames"]:
        if f["clip"] == "orbit":
            matrix = np.linalg.inv(np.array(f["transform_matrix"]) @ np.diag([1.0, -1, -1, 1]))
            placed[number["orbit", f["frame"]]] = matrix, info["w"] / 2 / np.tan(f["camera_angle_x"] / 2)
    return placed


def follow(splat, rows, clip, start, focal, astray=20.0, height=256, blurs=(0.06, 0.025, 0)):
    """The cameras of one clip that starts at a known one: {row number: (world to camera, focal length)}.

    A frame may look clearly less like the splat than the first one does, but not entirely different, and it may not be
    more than `astray` degrees from its planned place.
    """
    size = rows[0]["mask"].shape[::-1]
    camera = {"rotation": start[:3, :3].tolist(), "shift": start[:3, 3].tolist(), "focal": focal, "size": list(size)}
    right = start[0, :3] * [1, 1, 0]
    # No head: the "neck" is far above everything.
    person = Person([0, 0, 0], [0, 0, 1e3], 1.0, right / np.linalg.norm(right), moving_camera=True)
    view = View(camera, (0, 0, *size), height)
    found, ahead, worst = {}, 0.0, None
    for i in sorted((i for i, row in enumerate(rows) if row["clip"] == clip), key=lambda i: rows[i]["frame"]):
        row = rows[i]
        picture = view.cut(np.dstack([row["picture"][..., ::-1], row["mask"]]))
        target = torch.tensor(picture, dtype=torch.float32, device=DEVICE)
        way = torch.tensor([0, planned(clip, row["frame"])[1] + ahead, 0, 0, 0], dtype=torch.float32, device=DEVICE)
        pose = torch.zeros(12, device=DEVICE)
        for blur in (blurs, blurs[1:]):
            pose, error = align(splat, person, way, pose, [(view, target)], blurs=blur, head=False)
            way, pose = person.settle(way, pose)
        turned, shift = person.movement(way, pose)
        movement = np.eye(4)
        movement[:3, :3], movement[:3, 3] = turned.as_matrix(), shift
        matrix = start @ movement
        if worst is None:
            # The first place is known. A splat that is slightly too large seems too far away in all frames alike.
            worst, too_far = 1.5 * error + 0.15, matrix[:3, 3] - start[:3, 3]
            matrix = start.copy()
        else:
            matrix[:3, 3] -= too_far
        if error < worst and apart(seen_from(matrix), (row["turn"], row["height"])) < astray:
            found[i] = matrix, focal
            ahead = float(way[1]) - planned(clip, row["frame"])[1]
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips_dir")
    parser.add_argument("views_dir", help="from find_cameras.py --only orbit; gets the other clips as well")
    parser.add_argument("splat", help="fitted to the orbit alone")
    args = parser.parse_args(argv)
    rows, splat, views = read_frames(args.clips_dir), load_ply(args.splat), Path(args.views_dir)
    placed = known_cameras(rows, views)
    for clip in CLIPS[1:]:
        wanted = frame_at(int(clip.split("_")[1]))
        near = min(placed, key=lambda i: abs(rows[i]["frame"] - wanted) if rows[i]["clip"] == "orbit" else 1e9)
        placed.update(follow(splat, rows, clip, *placed[near]))
    counts = {clip: [sum(rows[i]["clip"] == clip for i in placed), sum(row["clip"] == clip for row in rows)] for clip in CLIPS}
    write_views(rows, placed, views)
    text = report(rows, placed, {clip: count for clip, count in counts.items() if count[0]}, None)
    (views / "cameras.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
