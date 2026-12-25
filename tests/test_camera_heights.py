"""Checks data/multiface/prepare.py on a made-up recording, without the real data."""
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ["SPLAT_CPU"] = "1"
torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("gsplat")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
from PIL import Image  # noqa: E402
import fit_splat  # noqa: E402
import splats  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from test_real_person import random_splat  # noqa: E402

spec = importlib.util.spec_from_file_location("multiface_prepare", ROOT / "data/multiface/prepare.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)

TILT = Rotation.from_euler("xyz", [170, 20, 35], degrees=True).as_matrix()  # the recording's own axes
MIDDLE = np.array([30.0, -80.0, 1000.0])  # millimetres


def dome(rings=((-25, 8), (0, 12), (30, 10), (60, 6)), distance=1.1):
    """Turn and height of cameras all around, and their matrices around an upright head at the origin, in metres."""
    turns, heights, places = [], [], []
    for height, count in rings:
        for k in range(count):
            a, e = math.radians(k * 360 / count), math.radians(height)
            turns.append((k * 360 / count + 180) % 360 - 180)
            heights.append(height)
            places.append(distance * np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]))
    return np.array(turns), np.array(heights, float), np.array(places)


def looking_at_the_head(place, off=(0.0, 0.0)):
    ahead = -place / np.linalg.norm(place) + [0, 0, off[0]]
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(ahead, right), ahead])
    return R, -R @ place


def test_sets_do_not_overlap_and_cover_all_heights():
    turns, heights, _ = dome(((-25, 10), (0, 20), (30, 20), (60, 10)))
    sets = prepare.split(turns, heights)
    kept = {i for name in prepare.BANDS for i in sets[name]}
    assert all(sets[name] for name in prepare.BANDS)
    assert not kept & set(sets["all"]) and len(kept) + len(sets["all"]) == len(turns)
    assert set(heights[sets["one"]]) == {0} and set(heights[sets["two"]]) == {0, 30}
    assert len(set(sets["spread"])) == len(sets["two"]) and set(heights[sets["spread"]]) == {-25, 0, 30, 60}
    assert len(set(sets["two-few"])) == len(sets["one"]) and set(heights[sets["two-few"]]) == {0, 30}
    assert len(set(sets["spread-few"])) == len(sets["one"]) and set(heights[sets["spread-few"]]) == {-25, 0, 30, 60}


def test_the_views_show_the_same_as_the_recording(tmp_path):
    """A splat is filmed by a tilted dome in millimetres. The prepared cameras must see it in the right place."""
    truth = random_splat(60, 0)
    truth["means"] = truth["means"] * 0.2
    truth["scales"] = truth["scales"] - 1.7
    turns, heights, places = dome()
    out, recording = tmp_path / "out", tmp_path / "rec"
    (out / "frames").mkdir(parents=True)
    (out / "masks").mkdir()
    recording.mkdir()
    rows, krt, width, height = [], [], 90, 130
    for i, place in enumerate(places):
        R, t = looking_at_the_head(place, off=(0.02,))
        K = np.array([[330.0, 0, 47.0], [0, 330.0, 60.0], [0, 0, 1]])
        viewmat = np.eye(4)
        viewmat[:3, :3], viewmat[:3, 3] = R, t
        colour, alpha, _ = splats.rasterize(
            truth["means"], torch.nn.functional.normalize(truth["quats"], dim=1), truth["scales"].exp(), torch.sigmoid(truth["opacities"]),
            (truth["sh0"][:, 0] * 0.28209479 + 0.5).clamp(0, 1), torch.tensor(viewmat, dtype=torch.float32),
            torch.tensor(K + [[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]], dtype=torch.float32), width, height, torch.zeros(3))
        alpha = alpha.clamp(1e-3, 1)
        Image.fromarray(((colour / alpha).clamp(0, 1) * 255).byte().numpy()).save(out / f"frames/{i}.png")
        Image.fromarray((alpha[..., 0] * 255).byte().numpy()).save(out / f"masks/{i}.png")
        rows.append({"file": f"frames/{i}.png", "camera": str(i)})
        # x_mm = TILT^T x * 1000 + MIDDLE, so the recorded camera is R TILT, 1000 t - R TILT MIDDLE.
        E = np.c_[R @ TILT, 1000 * t - R @ TILT @ MIDDLE]
        text = lambda m: "\n".join(" ".join(f"{v:.9g}" for v in row) for row in m)  # noqa: E731
        krt.append(f"{i}\n{text(K)}\n0 0\n{text(E)}\n")
    (recording / "KRT").write_text("\n".join(krt) + "\n")
    (out / "frames.json").write_text(json.dumps({"frames": rows}))
    front = str(int(np.flatnonzero((heights == 0) & (turns == 0))[0]))
    prepare.make_views(recording, out, half=0.17, size=64, front=front)

    views = splats.load_views(out, "all")
    assert "known" in views and views["known"].float().mean() > 0.6
    info = json.loads((out / "transforms_all.json").read_text())
    # The point the cameras look at moves a little, because they aim beside the head. The rest must agree.
    middle = prepare.upright(prepare.read_cameras(recording / "KRT"))[0]
    shift = torch.tensor(TILT @ (middle - MIDDLE) / 1000, dtype=torch.float32)
    moved = {**truth, "means": truth["means"] - shift}
    for i in (0, 7, 15, 25):
        drawn = splats.render(moved, views["viewmats"][i], views["Ks"][i], 64, torch.zeros(3))[0]
        unmoved = splats.render({**moved, "means": moved["means"] + 0.02}, views["viewmats"][i], views["Ks"][i], 64, torch.zeros(3))[0]
        off, worse = (((p - views["color"][i]) * views["known"][i]).abs().mean() for p in (drawn, unmoved))
        assert off < 0.2 * worse, (i, info["frames"][i]["turn"], info["frames"][i]["height"], off, worse)
    assert views["color"].mean() > 0.03


def test_unknown_parts_do_not_count(tmp_path):
    views = {"viewmats": torch.eye(4)[None].repeat(2, 1, 1), "size": 16, "alpha": torch.ones(2, 16, 16, 1), "fov": 0.5,
             "Ks": torch.tensor([[30.0, 0, 8], [0, 30.0, 8], [0, 0, 1]])[None].repeat(2, 1, 1)}
    views["viewmats"][0, 2, 3] = views["viewmats"][1, 2, 3] = 2.0
    views["viewmats"][1, :3, :3] = torch.tensor([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    views["alpha"][1, :, :8] = 0  # outside on this side
    strict = fit_splat.starting_points(views, 300)
    views["known"] = torch.ones(2, 16, 16, 1, dtype=torch.bool)
    views["known"][1, :, :8] = False  # not seen, so it proves nothing
    loose = fit_splat.starting_points(views, 300)
    side = lambda p: (p[:, 2] < 0).float().mean().item()  # noqa: E731
    assert side(strict) == 0 and side(loose) > 0.2


def test_scores_for_the_middle_only(tmp_path):
    """Something wrong at the edge must not count with --middle, and something wrong in the middle must."""
    import compare_splats

    right = {k: v[:1] for k, v in random_splat(2, 0).items()}
    right["means"], right["scales"] = torch.tensor([[0.0, 0, 0]]), torch.full((1, 3), -2.5)
    right["opacities"] = torch.full_like(right["opacities"], 4.0)
    beside = {k: torch.cat([v, v]) for k, v in right.items()}
    beside["means"] = torch.tensor([[0.0, 0, 0], [0.45, 0, 0.45]])
    camera = np.eye(4)
    camera[:3, :3], camera[1, 3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]], -2.0
    splat_view = torch.linalg.inv(torch.tensor(camera @ np.diag([1, -1, -1, 1]), dtype=torch.float32))
    size, fov = 48, 0.6
    K = torch.tensor([[size / 2 / math.tan(fov / 2), 0, size / 2], [0, size / 2 / math.tan(fov / 2), size / 2], [0, 0, 1]])
    colour, alpha = splats.render(right, splat_view, K, size, torch.zeros(3))[:2]
    alpha = alpha.clamp(0, 1)
    rgba = torch.cat([(colour / alpha.clamp_min(1e-3)).clamp(0, 1), alpha], -1)
    (tmp_path / "views").mkdir()
    Image.fromarray((rgba * 255).round().byte().numpy(), "RGBA").save(tmp_path / "views/0.png")
    (tmp_path / "transforms_x.json").write_text(json.dumps({"camera_angle_x": fov, "w": size, "h": size, "frames": [
        {"file_path": "views/0.png", "transform_matrix": camera.tolist()}]}))
    empty = {**right, "opacities": right["opacities"] - 20}
    scores = compare_splats.compare(tmp_path, tmp_path / "out", {"right": right, "beside": beside, "empty": empty}, ("x",), middle=0.5)
    psnr = {name: s["x"]["psnr"] for name, s in scores.items()}
    assert abs(psnr["right"] - psnr["beside"]) < 0.1 and psnr["empty"] < psnr["right"] - 10
