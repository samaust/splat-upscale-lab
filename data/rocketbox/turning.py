"""Film a Rocketbox character that turns around once in front of a fixed camera, with everything known.

    work/blender-venv/bin/python data/rocketbox/turning.py CHARACTER_FOLDER OUT_DIR

Like a real person: the head turns ahead of the body, the body sways a little, and the light stays where it is.
OUT_DIR gets cut-out frames, frames.json for tools/fit_video.py, camera.json, and truth.json with the turn of the
body and the head in each frame. The first frame shows the character in the pose of the usual test set.
"""
import argparse
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from render import load_character, setup_render

RATE, SECONDS = 25, 12.4
HEAD_LEAD = 14  # degrees, at full speed


def motion(seconds):
    """Degrees that the body has turned, how far the head is ahead, and the sway in metres."""
    part = min(max((seconds - 1.3) / (SECONDS - 2.6), 0), 1)
    turn = 360 * (part - math.sin(2 * math.pi * part) / (2 * math.pi) * 0.6)
    ahead = HEAD_LEAD * math.sin(2 * math.pi * part) if part < 0.5 else HEAD_LEAD * 0.4 * math.sin(2 * math.pi * part)
    sway = (0.02 * math.sin(math.pi * part) ** 2, 0.03 * math.sin(2 * math.pi * part), 0.006 * math.sin(6 * math.pi * part) ** 2)
    return turn, ahead, sway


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
    camera.location = (0, nose[1] - 2.85, nose[2] - 0.45)
    camera.rotation_euler = Vector((0, 1, 0)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    start = armature.matrix_world.copy()
    pose = {bone.name: bone.matrix_basis.copy() for bone in armature.pose.bones}

    frames, truth = [], {}
    for number in range(0, round(RATE * SECONDS), args.every):
        turn, ahead, sway = motion(number / RATE)
        armature.matrix_world = start
        for bone in armature.pose.bones:
            bone.matrix_basis = pose[bone.name]
        bpy.context.view_layer.update()
        turn_bone(armature, "Bip01 Head", ahead)  # not the neck: the arms hang on it
        armature.matrix_world = Matrix.Translation(sway) @ Matrix.Rotation(math.radians(turn), 4, "Z") @ start
        bpy.context.view_layer.update()
        path = f"frames/{number:04d}.png"
        scene.render.filepath = str(out / path)
        bpy.ops.render.render(write_still=True)
        frames.append({"file": path, "frame": number, "seconds": number / RATE, "kept": len(frames) % 8 == 4})
        truth[number] = {"turn": turn, "head": turn + ahead, "sway": sway}
    (out / "frames.json").write_text(json.dumps({"size": [width, height], "frames": frames}, indent=1))
    c2w = np.array(camera.matrix_world) @ np.diag([1, -1, -1, 1])
    w2c = np.linalg.inv(c2w)
    (out / "camera.json").write_text(json.dumps({"rotation": w2c[:3, :3].tolist(), "shift": w2c[:3, 3].tolist(),
                                                 "focal": focal, "size": [width, height]}))
    (out / "truth.json").write_text(json.dumps(truth, indent=1))


if __name__ == "__main__":
    main()
