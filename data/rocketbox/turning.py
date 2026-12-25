"""Film a Rocketbox character that turns around in front of a camera, with everything known.

    work/blender-venv/bin/python data/rocketbox/turning.py CHARACTER_FOLDER OUT_DIR
    work/blender-venv/bin/python data/rocketbox/turning.py CHARACTER_FOLDER OUT_DIR --turns 2 --seconds 20 --rise 55
    work/blender-venv/bin/python data/rocketbox/turning.py CHARACTER_FOLDER OUT_DIR --check

Like a real person: the head turns ahead of the body, the body sways a little, and the light stays where it is.
The first frame shows the character in the pose of the usual test set, and is the same for all videos.

With --rise, the camera is held in a hand. It goes up by that many degrees around the head, comes nearer, and shakes.

OUT_DIR gets cut-out frames, frames.json for tools/fit_video.py, camera.json, and truth.json with the turn of the
body and the head in each frame, and the movement of the body as the first camera would see it. With --check there is
no video but pictures from all sides and several heights, only for scoring, with the movement in frames.json.
"""
import argparse
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from render import load_character, setup_render

RATE = 25
DISTANCE = 2.85  # of the first frame, in metres
HEAD_LEAD = 14  # degrees, at full speed


def progress(seconds, length):
    return min(max((seconds - 1.3) / (length - 2.6), 0), 1)


def motion(seconds, length=12.4, turns=1):
    """Degrees that the body has turned, how far the head is ahead, and the sway in metres."""
    part = progress(seconds, length)
    turn = 360 * turns * (part - math.sin(2 * math.pi * part) / (2 * math.pi) * 0.6)
    ahead = HEAD_LEAD * math.sin(2 * math.pi * part) if part < 0.5 else HEAD_LEAD * 0.4 * math.sin(2 * math.pi * part)
    sway = (0.02 * math.sin(math.pi * part) ** 2, 0.03 * math.sin(2 * math.pi * part), 0.006 * math.sin(6 * math.pi * part) ** 2)
    return turn, ahead, sway


def camera_place(nose, rise, distance, lift=0.0, shake=(0, 0, 0), roll=0.0):
    """Camera to world, for a camera `rise` degrees above the first one, which looks level at the chest."""
    aim = Vector((0, nose[1], nose[2] - 0.45 + lift))
    back = Vector((0, -math.cos(math.radians(rise)), math.sin(math.radians(rise))))
    place = aim + distance * back + Vector(shake)
    look = (aim - place + 0.4 * Vector(shake)).to_track_quat("-Z", "Y")
    return Matrix.Translation(place) @ look.to_matrix().to_4x4() @ Matrix.Rotation(math.radians(roll), 4, "Z")


def hand_held(nose, seconds, length, rise):
    """The camera at one moment, on its way up."""
    if not rise:
        return camera_place(nose, 0, DISTANCE)
    part = progress(seconds, length)
    part = part * part * (3 - 2 * part)
    s = seconds
    shake = (0.05 * math.sin(1.1 * s), 0.05 * math.sin(0.7 * s), 0.03 * math.sin(1.7 * s))
    return camera_place(nose, rise * part, DISTANCE - 0.75 * part, 0.15 * part, shake, 1.5 * math.sin(0.9 * s))


def turn_bone(armature, name, degrees):
    """Turn a bone, and all that hangs on it, around the vertical through its start."""
    bone = armature.pose.bones[name]
    up = armature.matrix_world.to_3x3().inverted() @ Vector((0, 0, 1))
    around = Matrix.Translation(bone.head) @ Matrix.Rotation(math.radians(degrees), 4, up.normalized()) @ Matrix.Translation(-bone.head)
    bone.matrix = around @ bone.matrix
    bpy.context.view_layer.update()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character")
    parser.add_argument("out_dir")
    parser.add_argument("--seconds", type=float, default=12.4)
    parser.add_argument("--turns", type=int, default=1)
    parser.add_argument("--rise", type=float, default=0, help="degrees that the camera goes up, 0 for a fixed one")
    parser.add_argument("--check", action="store_true", help="pictures for scoring instead of a video")
    parser.add_argument("--every", type=int, default=4, help="draw one frame in this many")
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out_dir).resolve()
    (out / "frames").mkdir(parents=True, exist_ok=True)

    _, _, head, nose = load_character(args.character)
    scene, camera = setup_render(args.samples, args.threads)
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    armature.animation_data_clear()
    width, height = args.width, round(args.width * 2160 / 4096)
    scene.render.resolution_x, scene.render.resolution_y = width, height
    focal = width / 2 / math.tan(math.radians(52.4) / 2)
    camera.data.sensor_fit, camera.data.angle = "HORIZONTAL", math.radians(52.4)
    first = camera_place(nose, 0, DISTANCE)
    start = armature.matrix_world.copy()
    pose = {bone.name: bone.matrix_basis.copy() for bone in armature.pose.bones}

    frames, truth = [], {}
    if args.check:
        shots = [(n, (turn, 0, (0, 0, 0)), camera_place(nose, rise, 2.3, 0.15)) for n, (rise, turn) in
                 enumerate((rise, turn + rise) for rise in (0, 20, 40, 60) for turn in range(0, 360, 45))]
    else:
        shots = [(n, motion(n / RATE, args.seconds, args.turns), hand_held(nose, n / RATE, args.seconds, args.rise))
                 for n in range(0, round(RATE * args.seconds), args.every)]
    for number, (turn, ahead, sway), place in shots:
        armature.matrix_world = start
        for bone in armature.pose.bones:
            bone.matrix_basis = pose[bone.name]
        bpy.context.view_layer.update()
        turn_bone(armature, "Bip01 Head", ahead)  # not the neck: the arms hang on it
        body = Matrix.Translation(sway) @ Matrix.Rotation(math.radians(turn), 4, "Z")
        armature.matrix_world = body @ start
        camera.matrix_world = place
        bpy.context.view_layer.update()
        path = f"frames/{number:04d}.png"
        scene.render.filepath = str(out / path)
        bpy.ops.render.render(write_still=True)
        movement = [list(row) for row in first @ place.inverted() @ body]
        frames.append({"file": path, "frame": number, "seconds": number / RATE, "kept": args.check or len(frames) % 8 == 4})
        if args.check:
            frames[-1]["movement"] = movement
        truth[number] = {"turn": turn, "head": turn + ahead, "sway": sway, "movement": movement}
    (out / "frames.json").write_text(json.dumps({"size": [width, height], "frames": frames}, indent=1))
    c2w = np.array(first) @ np.diag([1, -1, -1, 1])
    w2c = np.linalg.inv(c2w)
    (out / "camera.json").write_text(json.dumps({"rotation": w2c[:3, :3].tolist(), "shift": w2c[:3, 3].tolist(),
                                                 "focal": focal, "size": [width, height]}))
    (out / "truth.json").write_text(json.dumps(truth, indent=1))


if __name__ == "__main__":
    main()
