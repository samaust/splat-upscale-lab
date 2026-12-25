"""How far off are the cameras that tools/locate_photos.py found?

    python experiments/camera_accuracy.py SNAPSHOTS/truth.json PLACED/transforms_photos.json

"On the face" is how far a point of the face lands from where it should be, in millimetres at the face.
"""
import json
import re
import sys

import numpy as np

truth, placed = (json.load(open(p)) for p in sys.argv[1:3])
face = np.array(truth["face"])
points = np.random.default_rng(0).normal(size=(400, 3))
points = face + 0.09 * points / np.linalg.norm(points, axis=1, keepdims=True)
half = np.array([truth["w"], truth["h"]]) / 2


def project(R, t, focal):
    seen = points @ R.T + t
    return seen[:, :2] / seen[:, 2:] * focal + half


print("| Photo | On the face | Viewing angle | Position | Zoom |\n| ---: | ---: | ---: | ---: | ---: |")
for frame in placed["frames"]:
    found = frame["source"]
    i = int(re.findall(r"\d+", found["file"])[-1])
    c2w = np.array(truth["frames"][i]["transform_matrix"])
    R = (c2w[:3, :3] @ np.diag([1, -1, -1])).T
    right, focal = c2w[:3, 3], truth["frames"][i]["focal"]
    R2, t2 = np.array(found["rotation"]), np.array(found["shift"])
    guess = -R2.T @ t2
    distance = np.linalg.norm(right - face)
    off = np.linalg.norm(project(R2, t2, found["focal"]) - project(R, -R @ right, focal), axis=1).mean() * distance / focal
    a, b = ((p - face) / np.linalg.norm(p - face) for p in (guess, right))
    print(f"| {i} | {off * 1000:.1f} mm | {np.degrees(np.arccos(min(a @ b, 1))):.1f}° | "
          f"{np.linalg.norm(guess - right) * 100:.1f} cm | x{found['focal'] / focal:.2f} |")
