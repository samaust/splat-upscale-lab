"""Pictures of a Rocketbox character for methods/multi_orbit, and what perfect clips would show.

    work/blender-venv/bin/python data/rocketbox/clips.py CHARACTER_FOLDER OUT_DIR            # the four pictures
    work/blender-venv/bin/python data/rocketbox/clips.py CHARACTER_FOLDER OUT_DIR --clips    # and true clips
    work/blender-venv/bin/python data/rocketbox/clips.py CHARACTER_FOLDER OUT_DIR --check    # and views for scoring

OUT_DIR gets references/{000,090,180,270}.png with transforms_references.json: the front, right side, back and left
side, seen from the height of the middle of the body through a 50 mm lens. With --clips it also gets frames/ and
frames.json, like the ones of make_clips.py but drawn from the character itself, and transforms_true.json. With --check it gets views from between the
four pictures: the whole body from the front, sides, back, above and below, and the head from above.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2] / "tools")]
from clip_paths import CLIPS, FRAMES, STARTS, camera_axes, direction, planned  # noqa: E402
from render import FACE_FOV, load_character, setup_render  # noqa: E402

WIDTH, HEIGHT = 768, 1024
FOV = 2 * math.atan(36 / 2 / 50)  # from top to bottom, with a 50 mm lens on its side
CHECK = {"front": [(22.5, 0), (337.5, 0)], "side": [(t, 0) for t in (67.5, 112.5, 247.5, 292.5)], "back": [(157.5, 0), (202.5, 0)],
         "above": [(22.5 + 45 * k, 35) for k in range(8)], "below": [(22.5 + 45 * k, -30) for k in range(8)],
         "head_above": [(22.5 + 45 * k, 45) for k in range(8)]}
FILL = 0.86  # of the height or width of the picture


def place(camera, center, distance, turn, height):
    right, down, forward = (Vector(v) for v in camera_axes(turn, height))
    rotation = Matrix((right, -down, -forward)).transposed()
    camera.matrix_world = Matrix.Translation(Vector(center) + distance * Vector(direction(turn, height))) @ rotation.to_4x4()
    bpy.context.view_layer.update()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character")
    parser.add_argument("out_dir")
    parser.add_argument("--clips", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--every", type=int, default=2)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out_dir).resolve()
    low, high, head, nose = load_character(args.character)
    scene, camera = setup_render(args.samples, args.threads)
    camera.data.sensor_fit, camera.data.angle, camera.data.clip_start = "VERTICAL", FOV, 0.01
    center, size = (low + high) / 2, high - low
    # Everything has to fit from every side, so the width counts for a turned body too.
    tall, wide = size[2], np.hypot(size[0], size[1])
    distance = float(max(tall, wide * HEIGHT / WIDTH) / FILL / 2 / math.tan(FOV / 2) + size[1] / 2)

    def shoot(path, turn, height, width, middle=center, away=distance, fov=FOV):
        scene.render.resolution_x, scene.render.resolution_y = width, HEIGHT
        camera.data.angle = fov
        place(camera, middle, away, turn, height)
        scene.render.filepath = str(out / path)
        bpy.ops.render.render(write_still=True)
        return [list(row) for row in camera.matrix_world]

    # Square, like the test pictures. make_clips.py takes the middle.
    frames = [{"file_path": f"references/{turn:03d}.png", "transform_matrix": shoot(f"references/{turn:03d}.png", turn, 0, HEIGHT)}
              for turn in STARTS]
    info = {"camera_angle_x": FOV, "w": HEIGHT, "h": HEIGHT, "frames": frames}
    (out / "transforms_references.json").write_text(json.dumps(info, indent=1))
    if args.check:
        around_head = np.array([nose[0], (nose[1] + head[1]) / 2, nose[2]])
        for name, places in CHECK.items():
            closer = {"middle": around_head, "away": 1.7, "fov": FACE_FOV} if name.startswith("head") else {}
            views = [{"file_path": f"{name}/{i}.png", "transform_matrix": shoot(f"{name}/{i}.png", *p, HEIGHT, **closer)}
                     for i, p in enumerate(places)]
            (out / f"transforms_{name}.json").write_text(json.dumps({**info, "camera_angle_x": closer.get("fov", FOV), "frames": views}, indent=1))
    if not args.clips:
        return
    rows, true = [], []
    for clip in CLIPS:
        for frame in range(0, FRAMES, args.every):
            turn, height = planned(clip, frame)
            path = f"frames/{clip}_{frame:03d}.png"
            matrix = shoot(path, turn, height, WIDTH)
            rows.append({"file": path, "clip": clip, "frame": frame, "turn": turn, "height": height})
            true.append({"file_path": path, "transform_matrix": matrix})
    (out / "frames.json").write_text(json.dumps({"frames": rows}, indent=1))
    (out / "transforms_true.json").write_text(json.dumps({**info, "frames": true}, indent=1))


if __name__ == "__main__":
    main()
