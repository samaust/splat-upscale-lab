"""How well the turns of body and head were found, for the made-up videos of data/rocketbox/turning.py.

    python experiments/turning_accuracy.py truth.json MOTION.json

If the camera moved, also how well its height was found. Its other movements are part of the place of the body.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from turning import Person  # noqa: E402


def errors(truth, motion):
    """For each frame, how far off are the turns of body and head and the height, in degrees, and the place, in millimetres."""
    person, rows = Person(motion["axis"], motion["neck"], motion["softness"], motion["right"], motion["moving_camera"]), []
    for row in motion["frames"]:
        true, pose = truth[str(row["frame"])], torch.tensor(row["pose"], dtype=torch.float64)
        way, _ = person.settle([row["turn"], row["height"], *row["shift"]], pose)
        true_way, _ = person.way_from(true["movement"])
        # The head turns first, inside the body, so its rotation is applied before that of the body.
        x, y, _ = Rotation.from_rotvec(pose[6:9].numpy()).apply([0, -1, 0])
        body = (way - true_way).cpu().numpy()
        head = body[0] + np.degrees(np.arctan2(x, -y)) - (true["head"] - true["turn"])
        rows.append([(body[0] + 180) % 360 - 180, (head + 180) % 360 - 180, body[1], 1000 * np.linalg.norm(body[2:])])
    return np.abs(rows)


def main():
    truth, motion = (json.load(open(path)) for path in sys.argv[1:3])
    off = errors(truth, motion)
    print("| | Mean | Worst |\n| --- | ---: | ---: |")
    names = ("Turn of the body", "Turn of the head", "Height of the camera", "Place of the body")
    for name, unit, column in zip(names, ("°", "°", "°", " mm"), off.T):
        print(f"| {name} | {column.mean():.1f}{unit} | {column.max():.1f}{unit} |")


if __name__ == "__main__":
    main()
