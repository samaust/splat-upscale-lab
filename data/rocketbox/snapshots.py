"""Pictures of a Rocketbox character as someone might take them by hand, with their true cameras.

    work/blender-venv/bin/python data/rocketbox/snapshots.py CHARACTER_FOLDER OUT_DIR
    work/tools-venv/bin/python data/rocketbox/snapshots.py --finish OUT_DIR

They are upright, off-centre and tilted, with different distances, zooms and lighting. The first step
draws them. The second adds a busy background, a colour cast and noise, and writes photo_*.jpg without
any EXIF data. truth.json has the cameras. The first three show the front, left and right.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

SOFT, LEFT, RIGHT = (0.25, -0.45, 0.85), (-0.8, -0.5, 0.4), (0.9, -0.3, 0.2)  # where the light comes from
PLAIN, WARM, COOL = (1, 1, 1), (1.08, 1, 0.85), (0.9, 1, 1.1)
# turn, height (degrees), distance (m), view from top to bottom, roll (degrees), aim beside the face (m), light, cast
SHOTS = [
    (4, 0, 1.2, 38, 2, (0.03, -0.06), SOFT, PLAIN),
    (-42, 6, 1.0, 45, -4, (-0.05, -0.08), SOFT, PLAIN),
    (47, -5, 1.5, 30, 3, (0.06, -0.03), SOFT, PLAIN),
    (8, 10, 0.7, 60, -3, (0.0, -0.05), LEFT, WARM),
    (-30, -8, 2.5, 17, 5, (0.02, 0.02), LEFT, COOL),
    (33, 12, 1.3, 36, -6, (-0.04, -0.1), RIGHT, WARM),
]
WIDTH, HEIGHT = 1200, 1600


def draw(character, out):
    import bpy
    from mathutils import Matrix, Vector
    from render import load_character, setup_render

    _, _, head, nose = load_character(character)
    scene, camera = setup_render(24, 0)
    face = Vector((nose[0], (nose[1] + head[1]) / 2, nose[2]))
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    camera.data.sensor_fit, camera.data.clip_start = "VERTICAL", 0.01
    frames = []
    for i, (turn, height, distance, view, roll, (right, up), light, cast) in enumerate(SHOTS):
        for material in bpy.data.materials:
            for node in material.node_tree.nodes if material.use_nodes else ():
                if node.type == "VECT_MATH":
                    node.inputs[1].default_value = Vector(light).normalized()
                if node.type == "MAP_RANGE":
                    node.inputs["To Min"].default_value = 0.55 if light == SOFT else 0.35
        a, e = math.radians(turn), math.radians(height)
        out_of_face = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        position = face + out_of_face * distance
        aim = face + (-out_of_face).to_track_quat("-Z", "Y").to_matrix() @ Vector((right, up, 0))
        rotation = (aim - position).to_track_quat("-Z", "Y").to_matrix() @ Matrix.Rotation(math.radians(roll), 3, "Z")
        camera.matrix_world = Matrix.Translation(position) @ rotation.to_4x4()
        camera.data.angle = math.radians(view)
        bpy.context.view_layer.update()
        scene.render.filepath = str(out / f"cut_out_{i}.png")
        bpy.ops.render.render(write_still=True)
        frames.append({"transform_matrix": [list(r) for r in camera.matrix_world], "cast": cast,
                       "focal": HEIGHT / 2 / math.tan(math.radians(view) / 2)})
    (out / "truth.json").write_text(json.dumps({"w": WIDTH, "h": HEIGHT, "face": list(face), "frames": frames}, indent=1))


def finish(out):
    import cv2
    from PIL import Image

    rng = np.random.default_rng(1)
    for i, frame in enumerate(json.loads((out / "truth.json").read_text())["frames"]):
        rgba = np.asarray(Image.open(out / f"cut_out_{i}.png"), np.float32) / 255
        background = sum(part * cv2.resize(rng.random((n * 4 // 3, n, 3)).astype(np.float32), (WIDTH, HEIGHT),
                                           interpolation=cv2.INTER_CUBIC) for n, part in ((3, 0.45), (12, 0.2), (60, 0.12)))
        photo = (rgba[..., :3] * frame["cast"]).clip(0, 1) * rgba[..., 3:] + background * (1 - rgba[..., 3:])
        photo = (photo + rng.normal(0, 0.01, photo.shape)).clip(0, 1)
        Image.fromarray((photo * 255).round().astype(np.uint8)).save(out / f"photo_{i}.jpg", quality=92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character", nargs="?")
    parser.add_argument("out_dir")
    parser.add_argument("--finish", action="store_true")
    args = parser.parse_args()
    folder = Path(args.out_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if args.finish:
        finish(folder)
    else:
        draw(args.character, folder)
