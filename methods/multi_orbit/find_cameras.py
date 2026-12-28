"""Find where each frame of the clips was seen from, with COLMAP, and write them as views for tools/fit_clips.py.

    work/orbit_splat/fit-venv/bin/python methods/multi_orbit/find_cameras.py CLIPS_DIR OUT_DIR

CLIPS_DIR comes from make_clips.py and cut_out.py. All clips are solved together, each with a lens of its own. Only
the person is used, because the plain background has nothing to hold on to. The planned paths tell which frames can
show the same side, so only those are compared.

OUT_DIR gets square pictures and transforms_clips.json, with Z up, the person in the middle and looking along -Y, and
cameras.md, which says how close the clips came to their planned paths.
"""
import argparse
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from clip_paths import apart, direction  # noqa: E402

THREADS = min(16, os.cpu_count() or 1)  # more can crash its OpenBLAS
START_ANGLES = (8.0, 6.0, 4.0)  # degrees between the first two frames, at each attempt
GREY = 128


def without_background(picture, mask, reach=12):
    """The colours of the person alone. At a soft edge, a dark background would shine through as a dark rim."""
    share = mask.astype(np.float32) / 255
    empty = (share < 0.02).astype(np.float32)
    # The background around each place, from the pixels nearby that show nothing else.
    size = (2 * reach + 1, 2 * reach + 1)
    amount = cv2.blur(empty, size)[..., None]
    around = cv2.blur(picture.astype(np.float32) * empty[..., None], size) / np.maximum(amount, 1e-6)
    share = share[..., None]
    alone = (picture - (1 - share) * around) / np.maximum(share, 0.05)
    edge = (share > 0.02) & (share < 0.98) & (amount > 1e-3)
    return np.where(edge, alone, picture).clip(0, 255).round().astype(np.uint8)


def read_frames(folder, only=None):
    """The rows of frames.json, with the picture on grey and the outline of the person."""
    rows = json.loads((Path(folder) / "frames.json").read_text())["frames"]
    rows = [row for row in rows if not only or row["clip"] in only]
    for row in rows:
        path = Path(folder) / row["file"]
        picture = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if picture is None:
            raise SystemExit(f"{path} is missing")
        if picture.shape[2] == 4:
            row["mask"] = picture[..., 3]
            share = picture[..., 3:].astype(np.float32) / 255
            row["picture"] = (picture[..., :3] * share + GREY * (1 - share)).round().astype(np.uint8)
        else:
            row["mask"] = cv2.imread(str(Path(folder) / "masks" / f"{path.stem}.png"), cv2.IMREAD_GRAYSCALE)
            if row["mask"] is None:
                raise SystemExit(f"{path} has no outline, run cut_out.py first")
            row["picture"] = without_background(picture, row["mask"])
    return rows


def pairs_to_compare(rows, within):
    """Frames that should see nearly the same side."""
    places = [(row["turn"], row["height"]) for row in rows]
    return [(i, j) for i in range(len(rows)) for j in range(i + 1, len(rows)) if apart(places[i], places[j]) <= within]


def solve(rows, within=35.0):
    """COLMAP's largest model as {row number: (world to camera, focal length)}, and its error in pixels."""
    import pycolmap

    names = [f"{row['clip']}/{row['frame']:03d}.png" for row in rows]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for name, row in zip(names, rows):
            for part, picture in (("images", row["picture"]), ("masks", (row["mask"] > 127).astype(np.uint8) * 255)):
                path = folder / part / (name + (".png" if part == "masks" else ""))
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), picture)
        pairs = pairs_to_compare(rows, within)
        (folder / "pairs.txt").write_text("\n".join(f"{names[i]} {names[j]}" for i, j in pairs))
        print(f"{len(rows)} frames, {len(pairs)} pairs to compare", flush=True)

        database, images = folder / "database.db", folder / "images"
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model, reader.mask_path = "SIMPLE_PINHOLE", str(folder / "masks")
        extraction, matching = pycolmap.FeatureExtractionOptions(), pycolmap.FeatureMatchingOptions()
        extraction.num_threads = matching.num_threads = THREADS
        pycolmap.extract_features(database, images, camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=reader,
                                  extraction_options=extraction)
        pairing = pycolmap.ImportedPairingOptions()
        pairing.match_list_path = str(folder / "pairs.txt")
        pycolmap.match_image_pairs(database, matching_options=matching, pairing_options=pairing)
        best = None
        for seed, angle in enumerate(START_ANGLES):
            options = pycolmap.IncrementalPipelineOptions()
            options.random_seed, options.num_threads = seed, THREADS
            options.mapper.init_min_tri_angle = angle
            (folder / f"sparse{seed}").mkdir()
            for model in pycolmap.incremental_mapping(database, images, folder / f"sparse{seed}", options).values():
                if best is None or model.num_reg_images() > best.num_reg_images():
                    best = model
            if best is not None and best.num_reg_images() >= 0.95 * len(rows):
                break
        placed = {}
        for image in best.images.values() if best else ():
            if image.has_pose:
                matrix = np.eye(4)
                matrix[:3] = image.cam_from_world().matrix()
                placed[names.index(image.name)] = matrix, float(best.cameras[image.camera_id].calibration_matrix()[0, 0])
        return placed, float(best.compute_mean_reprojection_error()) if best else math.inf


def check(rows, placed):
    """Stop if too much is missing for a splat from all sides."""
    counts = defaultdict(lambda: [0, 0])
    for i, row in enumerate(rows):
        counts[row["clip"]][0] += i in placed
        counts[row["clip"]][1] += 1
    lost = [f"{clip} ({n} of {total})" for clip, (n, total) in counts.items() if n < total / 2]
    if lost or len(placed) < 2 / 3 * len(rows):
        raise SystemExit(f"COLMAP placed {len(placed)} of {len(rows)} frames. Too few in: {', '.join(lost) or 'all clips'}. "
                         "Try --within 60, or solve only the orbit (--only orbit) and add the others with place_clips.py")
    return counts


def similarity(points, onto):
    """Scale, rotation and shift that bring points closest to others (Umeyama)."""
    a, b = points.mean(0), onto.mean(0)
    u, s, vt = np.linalg.svd((onto - b).T @ (points - a))
    sign = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ sign @ vt
    scale = np.trace(np.diag(s) @ sign) / ((points - a) ** 2).sum()
    return scale, rotation, b - scale * rotation @ a


def upright(rows, placed, height):
    """Turn and scale the cameras so that the orbit lies where it was planned, and the person is this tall."""
    orbit = [i for i in placed if rows[i]["clip"] == "orbit"]
    centers = {i: -m[:3, :3].T @ m[:3, 3] for i, (m, _) in placed.items()}
    _, rotation, _ = similarity(np.array([centers[i] for i in orbit]),
                                np.array([direction(rows[i]["turn"], 0) for i in orbit]))
    # The middle is the point that the cameras of the orbit look at.
    normal, offset = np.zeros((3, 3)), np.zeros(3)
    for i in orbit:
        across = np.eye(3) - np.outer(placed[i][0][2, :3], placed[i][0][2, :3])
        normal, offset = normal + across, offset + across @ centers[i]
    middle = np.linalg.solve(normal, offset)
    tall = []
    for i in orbit:
        lines = np.flatnonzero((rows[i]["mask"] > 127).any(axis=1))
        tall.append((lines[-1] - lines[0] + 1) / placed[i][1] * (placed[i][0][:3, :3] @ middle + placed[i][0][:3, 3])[2])
    scale = height / float(np.median(tall))
    moved = {}
    for i, (matrix, focal) in placed.items():
        out = np.eye(4)
        out[:3, :3] = matrix[:3, :3] @ rotation.T
        out[:3, 3] = -out[:3, :3] @ (scale * rotation @ (centers[i] - middle))
        moved[i] = out, focal
    return moved


def seen_from(matrix):
    """Turn (clockwise) and height of a camera, in degrees."""
    x, y, z = -matrix[:3, :3].T @ matrix[:3, 3]
    return math.degrees(math.atan2(-x, -y)) % 360, math.degrees(math.atan2(z, math.hypot(x, y)))


def report(rows, placed, counts, error):
    how = "" if error is None else f", with an error of {error:.2f} pixels"
    lines = [f"Placed {len(placed)} of {len(rows)} frames{how}.", "",
             "| Clip | Placed | Lens, pixels | Highest | Lowest | From the planned place, mean | Worst |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for clip, (n, total) in counts.items():
        ours = {i: seen_from(placed[i][0]) for i in placed if rows[i]["clip"] == clip}
        off = [apart(place, (rows[i]["turn"], rows[i]["height"])) for i, place in ours.items()]
        heights = [h for _, h in ours.values()]
        focal = next(placed[i][1] for i in ours)
        lines.append(f"| {clip} | {n} of {total} | {focal:.0f} | {max(heights):+.0f}° | {min(heights):+.0f}° | "
                     f"{np.mean(off):.1f}° | {max(off):.1f}° |")
    return "\n".join(lines) + "\n"


def write_views(rows, placed, out):
    """Square pictures with a transparent background, and their cameras."""
    (out / "pictures").mkdir(parents=True, exist_ok=True)
    height, width = rows[0]["mask"].shape
    size = max(height, width)
    top, left = (size - height) // 2, (size - width) // 2
    known = np.zeros((size, size), np.uint8)
    known[top:top + height, left:left + width] = 255
    cv2.imwrite(str(out / "known.png"), known)
    frames = []
    for i in sorted(placed):
        row, (matrix, focal) = rows[i], placed[i]
        square = np.zeros((size, size, 4), np.uint8)
        square[top:top + height, left:left + width] = np.dstack([row["picture"], row["mask"]])
        path = f"pictures/{row['clip']}_{row['frame']:03d}.png"
        cv2.imwrite(str(out / path), square)
        frames.append({"file_path": path, "known_path": "known.png", "clip": row["clip"], "frame": row["frame"],
                       "camera_angle_x": 2 * math.atan(size / 2 / focal),
                       "transform_matrix": (np.linalg.inv(matrix) @ np.diag([1.0, -1, -1, 1])).tolist()})
    info = {"camera_angle_x": frames[0]["camera_angle_x"], "w": size, "h": size, "frames": frames}
    (out / "transforms_clips.json").write_text(json.dumps(info, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--within", type=float, default=35, help="compare frames whose planned directions differ by less")
    parser.add_argument("--only", nargs="+", metavar="CLIP", help="leave out all other clips")
    parser.add_argument("--height", type=float, default=1.8, help="of what is visible of the person, in metres")
    args = parser.parse_args(argv)
    rows, out = read_frames(args.clips_dir, args.only), Path(args.out_dir)
    placed, error = solve(rows, args.within)
    counts = check(rows, placed)
    placed = upright(rows, placed, args.height)
    write_views(rows, placed, out)
    text = report(rows, placed, counts, error)
    (out / "cameras.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
