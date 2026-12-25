"""How well the turns of body and head were found, for the made-up video of data/rocketbox/turning.py.

    python experiments/turning_accuracy.py truth.json MOTION.json
"""
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def heading(turn, *poses):
    """Degrees around the vertical after a turn and rotation vectors on top of it, the last one first."""
    total = Rotation.identity()
    for pose in poses:
        total = Rotation.from_rotvec(pose) * total
    x, y, _ = (total * Rotation.from_euler("z", turn, degrees=True)).apply([0, -1, 0])
    return np.degrees(np.arctan2(x, -y))


def errors(truth, motion):
    """Degrees that body and head are off, and millimetres that the body is out of place, for each frame."""
    rows, axis = [], np.array(motion["axis"]) * [1, 1, 0]
    for row in motion["frames"]:
        true, pose = truth[str(row["frame"])], np.array(row["pose"])
        # The head turns first, inside the body, so its rotation is applied before that of the body.
        body = heading(row["turn"], pose[:3])
        head = heading(0, pose[6:9]) + body
        # The truth turns around the origin, the fit around its own axis.
        place = pose[3:6] + axis - (Rotation.from_rotvec(pose[:3]) * Rotation.from_euler("z", row["turn"], degrees=True)).apply(axis)
        rows.append([(body - true["turn"] + 180) % 360 - 180, (head - true["head"] + 180) % 360 - 180,
                     1000 * np.linalg.norm(place - true["sway"])])
    return np.abs(rows)


def main():
    truth, motion = (json.load(open(path)) for path in sys.argv[1:3])
    off = errors(truth, motion)
    print("| | Mean | Worst |\n| --- | ---: | ---: |")
    for name, unit, column in zip(("Turn of the body", "Turn of the head", "Place of the body"), ("°", "°", " mm"), off.T):
        print(f"| {name} | {column.mean():.1f}{unit} | {column.max():.1f}{unit} |")


if __name__ == "__main__":
    main()
