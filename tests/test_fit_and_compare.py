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
import fit_splat  # noqa: E402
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
    points, _ = fit_splat.starting_points(splats.load_views(data, "train"), 500)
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
