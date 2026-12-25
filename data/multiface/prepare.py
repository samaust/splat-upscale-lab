"""Turn one moment of a Multiface recording into a test set: one real head, seen from about 147 cameras at once.

    python data/multiface/prepare.py pictures RECORDING OUT_DIR
    python methods/orbit_splat/cut_out.py OUT_DIR          (in the environment of methods/orbit_splat)
    python data/multiface/prepare.py views RECORDING OUT_DIR

RECORDING holds KRT (the cameras) and images/EXPRESSION/CAMERA/FRAME.png. The first step corrects the colours. The
last one makes square pictures that look straight at the head, with their cameras, Z up, in metres, the head at the
origin and the face towards -Y, and sorts the cameras into sets:

  one     a single ring at the height of the face, like a person who turns around in front of a camera
  two     the same ring and a second one from above
  spread  as many cameras as `two`, but over all heights
  all     every camera that is not kept for scoring
  two-few, spread-few     as `two` and `spread`, but with only as many cameras as `one`
  low, level, high, top   kept for scoring, by height

Multiface is by Meta, CC BY-NC 4.0: https://github.com/facebookresearch/multiface
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
GAINS = np.array([1.4, 1.1, 1.6]) / 1.1  # the colour correction that the Multiface code uses for display
BANDS = {"low": (-90, -15), "level": (-15, 15), "high": (15, 42), "top": (42, 91)}  # degrees above the head's middle


def read_cameras(path):
    """Name: 3x3 intrinsics and 3x4 world-to-camera matrix, from a KRT file."""
    blocks = [b.splitlines() for b in Path(path).read_text().strip().split("\n\n")]
    numbers = {b[0].strip(): [np.array([float(v) for v in line.split()]) for line in b[1:]] for b in blocks if len(b) >= 8}
    for name, rows in numbers.items():
        if np.abs(rows[3]).max() > 1e-6:
            print(f"Camera {name} has lens distortion {rows[3]}, which is ignored")
    return {name: (np.stack(rows[:3]), np.stack(rows[4:7])) for name, rows in numbers.items()}


def correct(picture):
    """Raw camera colours (bytes) to colours for a screen."""
    light = np.clip(picture / 255 * GAINS - 3 / 255, 0, None) / (1 - 3 / 255) * 0.95
    return (np.clip(np.sqrt(light) - 15 / 255, 0, 1) * 255).round().astype(np.uint8)


def upright(cameras):
    """The point all cameras look at, and the upward direction, in world coordinates."""
    R, t = np.stack([E[:, :3] for _, E in cameras.values()]), np.stack([E[:, 3] for _, E in cameras.values()])
    places, axes = -np.einsum("nji,nj->ni", R, t), R[:, 2]
    across = np.eye(3) - axes[:, :, None] * axes[:, None, :]
    middle = np.linalg.solve(across.sum(0), np.einsum("nij,nj->i", across, places))
    up = -R[:, 1].mean(0)
    return middle, up / np.linalg.norm(up), places


def directions(places, middle, up, front):
    """Turn from the front camera and height of each camera, in degrees."""
    out = places - middle
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    ahead = front - middle
    ahead = ahead - ahead @ up * up
    ahead /= np.linalg.norm(ahead)
    left = np.cross(up, ahead)  # of the picture's right, seen from the front
    return np.degrees(np.arctan2(out @ left, out @ ahead)), np.degrees(np.arcsin(out @ up))


def far_apart(vectors, count):
    """Indices of `count` directions that are spread as evenly as possible, the first one included."""
    chosen, nearest = [0], vectors @ vectors[0]
    while len(chosen) < min(count, len(vectors)):
        chosen.append(int(nearest.argmin()))
        nearest = np.maximum(nearest, vectors @ vectors[chosen[-1]])
    return chosen


def split(turns, heights, keep_every=5, ring=10, second=(22, 42)):
    """Lists of camera indices for each set."""
    sets, train = {}, []
    for name, (low, high) in BANDS.items():
        band = sorted(np.flatnonzero((heights >= low) & (heights < high)), key=lambda i: turns[i])
        sets[name] = [int(i) for i in band[keep_every // 2::keep_every]]
        train += [int(i) for i in band if i not in sets[name]]
    sets["one"] = [i for i in train if abs(heights[i]) <= ring]
    sets["two"] = sets["one"] + [i for i in train if second[0] <= heights[i] <= second[1]]
    a, e = np.radians(turns), np.radians(heights)
    vectors = np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)], 1)

    def pick(cameras, count):  # evenly, starting nearest to the face
        first = min(cameras, key=lambda i: abs(turns[i]) + abs(heights[i]))
        order = [first] + [i for i in cameras if i != first]
        return [order[k] for k in far_apart(vectors[order], min(count, len(order)))]

    few, above = len(sets["one"]), sets["two"][len(sets["one"]):]
    sets["spread"] = pick(train, len(sets["two"]))
    sets["all"] = train
    sets["two-few"] = pick(sets["one"], few - few // 2) + (pick(above, few // 2) if above else [])
    sets["spread-few"] = pick(train, few)
    return sets


def find_front(folder, rows, heights):
    """The camera at the height of the face that sees it most from the front."""
    from locate_photos import FaceFinder

    faces, best = FaceFinder(), None
    for i, row in enumerate(rows):
        if abs(heights[i]) > 15:
            continue
        found = faces.find(np.asarray(Image.open(folder / row["file"]).convert("RGB")))
        if found is None:
            continue
        nose, left, right = found[[1, 234, 454], 0]
        if right > left and (best is None or abs((nose - left) / (right - left) - 0.5) < best[0]):
            best = (abs((nose - left) / (right - left) - 0.5), i)
    if best is None:
        raise SystemExit("No camera sees the face from the front: name one with --front")
    return best[1]


def square_view(picture, mask, K, E, turn, middle, scale, half, size):
    """Picture, outline and known area of a square camera at the same place that looks at the head, and its matrices."""
    # New world: x' = turn (x - middle) * scale, so the camera sees R turn^T x' + scale (R middle + t).
    R, t = E[:, :3] @ turn.T, (E[:, :3] @ middle + E[:, 3]) * scale
    place = -R.T @ t
    distance = np.linalg.norm(place)
    ahead = -place / distance
    right = np.cross(R[1], ahead)
    right /= np.linalg.norm(right)
    aimed = np.stack([right, np.cross(ahead, right), ahead])
    fov = 2 * math.asin(half / distance)
    focal = size / 2 / math.tan(fov / 2)
    new = np.array([[focal, 0, size / 2 - 0.5], [0, focal, size / 2 - 0.5], [0, 0, 1]])
    H = new @ aimed @ R.T @ np.linalg.inv(K)
    smooth = focal / K[0, 0]
    picture = picture.astype(np.float32)
    if smooth < 0.8:
        picture = cv2.GaussianBlur(picture, (0, 0), 0.5 / smooth)
    # Multiplied by the outline first, so that the background does not bleed into the edge.
    weight = mask.astype(np.float32) / 255
    known = cv2.warpPerspective(np.ones(mask.shape, np.float32), H, (size, size)) > 0.99
    alpha = cv2.warpPerspective(weight, H, (size, size))
    colour = cv2.warpPerspective(picture * weight[..., None], H, (size, size)) / np.maximum(alpha, 1e-3)[..., None]
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = aimed.T @ np.diag([1, -1, -1]), place
    rgba = np.dstack([colour.clip(0, 255), alpha * known * 255]).round().astype(np.uint8)
    return rgba, known, c2w, fov


def make_pictures(recording, out, expression=None, frame=None):
    folders = sorted(p for p in (recording / "images").glob("*") if expression in (None, p.name))
    if len(folders) != 1:
        raise SystemExit(f"Choose one with --expression: {', '.join(p.name for p in folders)}")
    names = sorted(set.intersection(*[{f.name for f in c.glob("*.png")} for c in folders[0].iterdir() if any(c.glob("*.png"))]))
    if not names:
        raise SystemExit("No frame was recorded by every camera")
    name = f"{frame}.png" if frame else names[len(names) // 2]
    (out / "frames").mkdir(parents=True, exist_ok=True)
    known, rows = read_cameras(recording / "KRT"), []
    for camera in sorted(folders[0].iterdir()):
        if camera.name in known and (camera / name).is_file():
            picture = np.asarray(Image.open(camera / name).convert("RGB"))
            if picture.mean() < 1.5:  # some cameras failed
                continue
            Image.fromarray(correct(picture)).save(out / "frames" / f"{camera.name}.png")
            rows.append({"file": f"frames/{camera.name}.png", "camera": camera.name})
    (out / "frames.json").write_text(json.dumps({"moment": name, "frames": rows}, indent=1))
    print(f"{len(rows)} cameras at frame {name}, one of {len(names)}")


def make_views(recording, out, half=0.17, size=1024, front=None):
    rows = json.loads((out / "frames.json").read_text())["frames"]
    cameras = read_cameras(recording / "KRT")
    cameras = {r["camera"]: cameras[r["camera"]] for r in rows}
    middle, up, places = upright(cameras)
    scale = 1e-3 if np.median(np.linalg.norm(places - middle, axis=1)) > 20 else 1.0  # millimetres or metres
    _, heights = directions(places, middle, up, places[0])
    lead = [r["camera"] for r in rows].index(front) if front else find_front(out, rows, heights)
    turns, heights = directions(places, middle, up, places[lead])
    ahead = places[lead] - middle
    ahead -= ahead @ up * up
    ahead /= np.linalg.norm(ahead)
    turn = np.stack([np.cross(up, ahead), -ahead, up])  # the face looks along -Y, its left side is at +X
    (out / "views").mkdir(exist_ok=True)
    (out / "known").mkdir(exist_ok=True)
    frames = []
    for i, row in enumerate(rows):
        picture = np.asarray(Image.open(out / row["file"]).convert("RGB"))
        mask = np.asarray(Image.open(out / "masks" / f"{row['camera']}.png").convert("L"))
        rgba, known, c2w, fov = square_view(picture, mask, *cameras[row["camera"]], turn, middle, scale, half, size)
        name = f"{row['camera']}.png"
        Image.fromarray(rgba, "RGBA").save(out / "views" / name)
        Image.fromarray((known * 255).astype(np.uint8)).save(out / "known" / name)
        frames.append({"file_path": f"views/{name}", "known_path": f"known/{name}", "transform_matrix": c2w.tolist(),
                       "camera_angle_x": fov, "turn": turns[i], "height": heights[i]})
    for name, chosen in split(turns, heights).items():
        info = {"camera_angle_x": float(np.mean([f["camera_angle_x"] for f in frames])), "w": size, "h": size,
                "frames": [frames[i] for i in chosen]}
        (out / f"transforms_{name}.json").write_text(json.dumps(info, indent=1))
        inside = heights[chosen] if chosen else np.zeros(1)
        print(f"{name}: {len(chosen)} cameras, {inside.min():.0f} to {inside.max():.0f} degrees high")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("pictures", "views"))
    parser.add_argument("recording", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--expression", help="if the recording has several")
    parser.add_argument("--frame", help="name of the moment (default: the middle one)")
    parser.add_argument("--front", help="camera that sees the face from the front (default: found by itself)")
    parser.add_argument("--half", type=float, default=0.17, help="metres from the middle of the head to the picture's edge")
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.step == "pictures":
        make_pictures(args.recording, args.out_dir, args.expression, args.frame)
    else:
        make_views(args.recording, args.out_dir, args.half, args.size, args.front)


if __name__ == "__main__":
    main()
