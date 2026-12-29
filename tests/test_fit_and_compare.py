"""Runs the real fitting and scoring code on a tiny scene, with the CPU renderer."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ["SPLAT_CPU"] = "1"
torch = pytest.importorskip("torch")
pytest.importorskip("gsplat")
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import adjust_splat  # noqa: E402
import compare_splats  # noqa: E402
import enlarge_frames  # noqa: E402
import fit_splat  # noqa: E402
import orbit_frames  # noqa: E402
import refine_splat  # noqa: E402
import side_views  # noqa: E402
import splats  # noqa: E402


def look_at(position):
    forward = -position / np.linalg.norm(position)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    c2w = np.eye(4)
    c2w[:3] = np.stack([right, np.cross(right, forward), -forward, position], axis=1)
    return c2w


def ball(position, fov, size, rays=4):
    """Exact picture of a ball, red where x > 0 and blue elsewhere, on a transparent background."""
    n = size * rays
    axis = ((np.arange(n) + 0.5) / n * 2 - 1) * math.tan(fov / 2)
    c2w = look_at(position)
    d = np.stack([np.tile(axis, (n, 1)), -np.tile(axis[:, None], (1, n)), -np.ones((n, n))], -1) @ c2w[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    b = d @ position
    disc = b**2 - (position @ position - 0.5**2)
    hit = position + d * (-b - np.sqrt(np.maximum(disc, 0)))[..., None]
    color = np.where(hit[..., :1] > 0, [0.9, 0.2, 0.1], [0.1, 0.2, 0.9])
    rgba = np.concatenate([color, np.ones((n, n, 1))], -1) * (disc > 0)[..., None]
    rgba = rgba.reshape(size, rays, size, rays, 4).mean((1, 3))
    rgba[..., :3] /= np.maximum(rgba[..., 3:], 1e-6)
    return Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA"), c2w


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root, fov, size = tmp_path_factory.mktemp("data"), math.radians(30), 48
    for name, count, phase in (("train", 14, 0.0), ("test", 3, 0.4), ("face", 2, 0.9)):
        (root / name).mkdir()
        frames = []
        for i in range(count):
            z, turn = -0.5 + 1.2 * i / count, i * 2.4 + phase
            ring = math.sqrt(1 - z * z)
            image, c2w = ball(2.6 * np.array([ring * math.cos(turn), ring * math.sin(turn), z]), fov, size)
            image.save(root / name / f"{i}.png")
            frames.append({"file_path": f"{name}/{i}.png", "transform_matrix": c2w.tolist()})
        info = {"camera_angle_x": fov, "w": size, "h": size, "frames": frames}
        (root / f"transforms_{name}.json").write_text(json.dumps(info))
    return root


def test_views_are_reduced_evenly(data):
    full, small = splats.load_views(data, "test"), splats.load_views(data, "test", 12)
    assert small["color"].shape == (3, 12, 12, 3)
    assert small["alpha"].mean() == pytest.approx(full["alpha"].mean().item(), abs=1e-5)
    with pytest.raises(ValueError):
        splats.load_views(data, "test", 13)


def test_starting_points_lie_on_the_subject(data):
    points = fit_splat.starting_points(splats.load_views(data, "train"), 500)
    assert len(points) == 500
    assert points.norm(dim=1).max() < 0.65  # ball radius is 0.5; the outline is slightly larger


def test_ply_round_trip(tmp_path):
    splat = {"means": torch.rand(5, 3), "scales": torch.rand(5, 3), "quats": torch.rand(5, 4),
             "opacities": torch.rand(5), "sh0": torch.rand(5, 1, 3), "shN": torch.rand(5, 15, 3)}
    splats.save_ply(tmp_path / "a.ply", splat)
    again = splats.load_ply(tmp_path / "a.ply")
    for key, value in splat.items():
        assert torch.allclose(again[key], value), key


def test_fill_gaps_adds_the_renderer_blur(data):
    views = splats.load_views(data, "train", 24)
    splat = {"means": torch.zeros(4, 3), "scales": torch.full((4, 3), -20.0)}
    pixel = 2.6 * 2 * math.tan(math.radians(15)) / 24
    widened = adjust_splat.fill_gaps(splat, views)["scales"].exp()
    assert torch.allclose(widened, torch.full((4, 3), math.sqrt(0.3) * pixel), rtol=1e-3)


def test_remove_faint():
    splat = {"opacities": torch.tensor([0.01, 0.5]).logit(), "means": torch.tensor([[0.0] * 3, [1.0] * 3])}
    assert adjust_splat.remove_faint(splat, 0.05)["means"].tolist() == [[1.0] * 3]


def test_fit_then_compare(data, tmp_path):
    views = splats.load_views(data, "train", 16)
    first = fit_splat.fit(views, steps=1, points=100, log_every=1000)
    fitted = fit_splat.fit(views, steps=300, points=100, sh_every=100, log_every=1000)
    splats.save_ply(tmp_path / "fitted.ply", fitted)
    means = compare_splats.compare(data, tmp_path / "out", {"first": first, "fitted": splats.load_ply(tmp_path / "fitted.ply")})
    assert means["fitted"]["test"]["psnr"] > means["first"]["test"]["psnr"] + 3
    assert len(list((tmp_path / "out").glob("*.jpg"))) == 5
    assert "| fitted | 9 |" in compare_splats.table(means, {"first": 9, "fitted": 9})


def test_fit_to_enlarged_pictures(data, tmp_path):
    views = splats.load_views(data, "train", 16)
    for i in range(14):  # a perfect upscaler: the true pictures on white
        picture = Image.open(data / f"train/{i}.png")
        Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB").save(tmp_path / f"{i:02d}.png")
    pictures = fit_splat.load_enlarged(tmp_path, views)
    first = fit_splat.fit(views, steps=1, points=100)
    sharp = fit_splat.fit_large(views, 48, 300, 100, pictures, sh_every=100)
    without_ai = fit_splat.fit_large(views, 48, 300, 100, sh_every=100)
    # The checks are made on black, so white Gaussians around the ball would show.
    true = splats.load_views(data, "test")

    def error(splat):
        with torch.no_grad():
            return sum((splats.render(splat, v, true["K"], 48, torch.zeros(3))[0] - c).abs().mean().item()
                       for v, c in zip(true["viewmats"], true["color"]))

    assert error(sharp) < 0.7 * error(first) and error(without_ai) < 0.7 * error(first)
    (tmp_path / "00.png").unlink()
    with pytest.raises(ValueError, match="13 pictures"):
        fit_splat.load_enlarged(tmp_path, views)


def small_splat():
    """Eight opaque dots on the corners of a cube, each its own colour."""
    corners = torch.tensor([[x, y, z] for x in (-0.3, 0.3) for y in (-0.3, 0.3) for z in (-0.3, 0.3)])
    return {"means": corners, "scales": torch.full((8, 3), math.log(0.08)), "quats": torch.tensor([[1.0, 0, 0, 0]] * 8),
            "opacities": torch.full((8,), 4.0), "sh0": (corners[:, None, :] * 5).clamp(-1.5, 1.5), "shN": torch.zeros(8, 15, 3)}


def test_orbit_can_be_read_back_from_the_same_cameras(tmp_path):
    splat = small_splat()
    center, radius = orbit_frames.framing(splat)
    assert np.allclose(center, 0, atol=1e-3) and radius == pytest.approx(0.3 * math.sqrt(3), rel=0.02)
    cameras = orbit_frames.orbit(center, 2.5, frames=5, turns=1, low=-20, high=30)
    assert cameras[0][1, 3] < -2  # the first camera is in front, on the -Y side
    orbit_frames.film(splat, tmp_path, cameras, math.radians(30), 32)
    views = splats.load_views(tmp_path, "frames")
    white = torch.ones(3)
    for i in range(5):
        image, _, _ = splats.render(splat, views["viewmats"][i], views["K"], 32, white)
        assert torch.allclose(image, views["color"][i] + 1 - views["alpha"][i], atol=0.02)
    assert (tmp_path / "video.mkv").stat().st_size > 0


def test_refine_moves_towards_the_enlarged_frames(tmp_path):
    truth = small_splat()
    cameras = orbit_frames.orbit(np.zeros(3), 2.5, frames=8, turns=1, low=-20, high=30)
    orbit_frames.film(truth, tmp_path / "small", cameras, math.radians(30), 16)
    orbit_frames.film(truth, tmp_path / "large", cameras, math.radians(30), 32)
    enlarge_frames.enlarge(tmp_path / "large", tmp_path / "enlarged", 32)
    pair = refine_splat.load_pair(tmp_path / "small", tmp_path / "enlarged")
    assert pair["high"].shape == (8, 32, 32, 3)

    def error(splat):
        with torch.no_grad():
            return sum((splats.render(splat, v, pair["high_K"], 32, torch.ones(3))[0] - h.float() / 255).abs().mean().item()
                       for v, h in zip(pair["viewmats"], pair["high"]))

    start = {**truth, "scales": truth["scales"] - 0.7, "opacities": truth["opacities"] - 3}
    refined = refine_splat.refine(start, [pair], steps=150)
    assert error(refined) < 0.5 * error(start)
    with pytest.raises(ValueError):
        refine_splat.load_pair(tmp_path / "small", tmp_path)


def test_changes_can_be_limited_to_a_sphere():
    before = small_splat()
    after = {**before, "sh0": before["sh0"] + 1}
    mixed = refine_splat.keep_changes_near(before, after, (0.3, 0.3, 0.3), 0.1)
    assert len(mixed["means"]) == 8
    near = (mixed["means"] - 0.3).norm(dim=1) < 0.1
    assert near.sum() == 1
    assert torch.allclose(mixed["sh0"][near], before["sh0"][(before["means"] - 0.3).norm(dim=1) < 0.1] + 1)


@pytest.fixture
def photo_scene(tmp_path):
    """A blurred start, a small film of the truth, and three sharp photos of it."""
    truth = small_splat()
    orbit_frames.film(truth, tmp_path / "film", orbit_frames.orbit(np.zeros(3), 2.5, 8, 1, -20, 30), math.radians(30), 8)
    photos = tmp_path / "data"
    orbit_frames.film(truth, photos, orbit_frames.orbit(np.zeros(3), 2.5, 3, 1, 0, 20), math.radians(30), 32)
    (photos / "transforms_closeup.json").write_text((photos / "transforms_frames.json").read_text())
    return truth, refine_splat.load_pair(tmp_path / "film", size=32), refine_splat.load_photos(photos / "closeup")


def test_photos_sharpen_the_splat(photo_scene):
    truth, film, photos = photo_scene
    start = {**truth, "scales": truth["scales"] + 0.6, "opacities": truth["opacities"] - 3}

    def error(splat):
        with torch.no_grad():
            pictures = [splats.render(splat, v, photos["K"], 32, torch.ones(3))[0] for v in photos["viewmats"]]
        return (torch.stack(pictures) - (photos["color"] + 1 - photos["alpha"])).abs().mean().item()

    refined = refine_splat.refine(start, [film], steps=150, photos=photos)
    assert error(refined) < 0.5 * error(start)


def test_camera_errors_are_corrected(photo_scene):
    truth, film, photos = photo_scene
    right = photos["viewmats"]
    wrong = refine_splat.disturb(right, 3, 2)
    centers = [torch.linalg.inv(m)[:, :3, 3] for m in (right, wrong)]
    assert 0.02 < (centers[0] - centers[1]).norm(dim=1).max() < 0.3
    cameras = refine_splat.CameraCorrection(wrong, refine_splat.looked_at(wrong))
    optimizer = torch.optim.Adam(cameras.parameters(), lr=2e-3)

    def error():
        pictures = [splats.render(truth, cameras(i), photos["K"], 32, torch.ones(3))[0] for i in range(3)]
        return (torch.stack(pictures) - (photos["color"] + 1 - photos["alpha"])).abs().mean()

    before = error().item()
    for _ in range(60):
        optimizer.zero_grad()
        error().backward()
        optimizer.step()
    assert error().item() < 0.4 * before


def test_shape_can_be_frozen(photo_scene):
    truth, film, photos = photo_scene
    start = {**truth, "sh0": truth["sh0"] * 0}
    refined = refine_splat.refine(start, [film], steps=40, photos=photos, shape_rate=0)
    assert torch.allclose(refined["means"], start["means"]) and torch.allclose(refined["scales"], start["scales"])
    assert (refined["sh0"] - truth["sh0"]).abs().mean() < 0.95 * truth["sh0"].abs().mean()


def test_side_cameras_circle_the_same_point():
    front = orbit_frames.orbit(np.array([0.0, 0, 1.6]), 1.7, 1, 1, 10, 10)[0]
    assert np.allclose(side_views.turned(front, 0, 0, 1.7), front)
    side = side_views.turned(front, 90, -10, 1.7)
    assert np.allclose(side[:3, 3], [1.7, 0, 1.6])  # level, on the +X side
    assert np.allclose(side[:3, 3] - 1.7 * side[:3, 2], [0, 0, 1.6])
    assert np.isclose(np.linalg.det(side[:3, :3]), 1)


def test_sharpened_views_are_put_back_and_the_most_faithful_is_kept(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import pick_views

    truth, size, fov = small_splat(), 128, math.radians(30)
    front = orbit_frames.orbit(np.zeros(3), 2.5, 1, 1, 0, 0)[0]
    side = side_views.turned(front, 35, 10, 2.5)
    orbit_frames.film(truth, tmp_path / "data", [front, side], fov, size)
    (tmp_path / "data/transforms_closeup.json").write_text((tmp_path / "data/transforms_frames.json").read_text())
    orbit_frames.film(truth, tmp_path / "views", [side], fov, size)
    sharp = pick_views.read(tmp_path / "data/frames/0001.png")
    (tmp_path / "tries").mkdir()

    def save(picture, name, folder="tries"):
        Image.fromarray((picture * 255).round().astype(np.uint8)).save(tmp_path / folder / name)

    save(cv2.GaussianBlur(sharp, (0, 0), 1.5), "0000.png", "views/frames")

    moved = cv2.warpAffine(sharp, np.float32([[1.03, 0, 2], [0, 1.03, -4]]), (size, size), borderValue=(1, 1, 1))
    save(moved * 0.95, "0000_0.png")
    save(np.ones_like(sharp) * 0.5, "0000_1.png")  # nothing to recognise in it

    def closeness(a, b):
        return -np.abs(a - (sharp if len(np.unique(a)) > 9 else b)).mean()

    rows = pick_views.pick(tmp_path / "views", tmp_path / "tries", tmp_path / "data/closeup", tmp_path / "out", closeness)
    assert [r["try"] for r in rows if r.get("chosen")] == ["0"]
    assert rows[1]["shift"] == float("inf")
    photos = refine_splat.load_photos(tmp_path / "out/photos")
    assert photos["color"].shape == (2, size, size, 3)
    result = photos["color"][1].numpy()
    assert np.abs(result - sharp).mean() < 0.35 * np.abs(moved * 0.95 - sharp).mean()
    assert "| 1 | 0 |" in pick_views.table(rows)
