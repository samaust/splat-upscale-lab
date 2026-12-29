import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from plyfile import PlyData

os.environ["SPLAT_CPU"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import fit_splat  # noqa: E402
import orbit_frames  # noqa: E402
import photo_set  # noqa: E402
import refine_splat  # noqa: E402
import splats  # noqa: E402

FOV = math.radians(30)


@pytest.fixture
def photos(tmp_path):
    """Nine photos of a ball of 0.3 m: six show it all, three only a part of it."""
    torch.manual_seed(0)
    points = torch.randn(400, 3)
    points = points / points.norm(dim=1, keepdim=True) * 0.3
    splat = {"means": points, "scales": torch.full((400, 3), math.log(0.04)), "quats": torch.tensor([[1.0, 0, 0, 0]]).repeat(400, 1),
             "opacities": torch.full((400,), 4.0), "sh0": torch.rand(400, 1, 3), "shN": torch.zeros(400, 0, 3)}
    cameras = orbit_frames.orbit(np.zeros(3), 1.8, 6, 1, -20, 40) + orbit_frames.orbit(np.array([0, 0, 0.2]), 0.9, 3, 1, 0, 30)
    orbit_frames.film(splat, tmp_path / "data", cameras, FOV, 64)
    return tmp_path


def test_every_eighth_picture_is_an_extra_copy(photos):
    paths = []
    for i in range(16):
        paths.append(photos / f"p{i:02d}.png")
        Image.new("RGB", (2, 2), (i, 0, 0)).save(paths[-1])
    photo_set.spread(paths, photos / "spread")
    pictures = sorted((photos / "spread").iterdir())
    assert [p.name for p in pictures] == [f"{i:04d}.png" for i in range(19)]
    shown = [Image.open(p).getpixel((0, 0))[0] for p in pictures]
    assert [v for i, v in enumerate(shown) if i % 8] == list(range(16))
    assert shown[::8] == [0, 7, 14]


def test_quaternions_give_the_same_rotation():
    generator = np.random.default_rng(0)
    rotations = [np.linalg.qr(generator.normal(size=(3, 3)))[0] for _ in range(20)]
    rotations = [r * np.sign(np.linalg.det(r)) for r in rotations] + [np.diag([1, -1, -1]), np.diag([-1, -1, 1]), np.eye(3)]
    for R in rotations:
        w, x, y, z = photo_set.quaternion(R)
        assert w * w + x * x + y * y + z * z == pytest.approx(1)
        again = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        np.testing.assert_allclose(again, R, atol=1e-9)


def test_photos_for_all_methods(photos):
    out = photos / "set"
    photo_set.main(["make", str(photos / "data"), str(out), "--set", "frames", "--size", "32", "--shrink", "average"])
    # As input for upscalers and for refine_splat.py: the same as loading the small photos directly.
    small, wanted = refine_splat.load_pair(out, size=64), splats.load_views(photos / "data", "frames", 32)
    assert torch.allclose(small["color"], wanted["color"], atol=0.01)
    assert torch.allclose(small["viewmats"], wanted["viewmats"], atol=1e-5)
    # As input for 3DGS programs: nine photos and two copies, on white.
    names = sorted(p.name for p in (out / "colmap/images").iterdir())
    assert len(names) == 11
    first = torch.tensor(np.asarray(Image.open(out / "colmap/images/0001.png")) / 255)
    assert torch.allclose(first.float(), wanted["color"][0] + 1 - wanted["alpha"][0], atol=0.01)
    cameras = [line.split() for line in (out / "colmap/sparse/0/cameras.txt").read_text().splitlines()]
    assert len(cameras) == 9 and float(cameras[0][4]) == pytest.approx(16 / math.tan(FOV / 2))
    images = (out / "colmap/sparse/0/images.txt").read_text().split("\n")
    assert [line.split()[-1] for line in images[::2] if line] == names
    numbers = [line.split() for line in images[::2] if line]
    assert numbers[0][1:9] == numbers[1][1:9]  # the copy has the camera of its photo
    np.testing.assert_allclose([float(v) for v in numbers[1][5:8]], wanted["viewmats"][0, :3, 3], atol=1e-5)
    vertex = PlyData.read(str(out / "colmap/sparse/0/points3D.ply"))["vertex"]
    assert len(vertex["x"]) == 10_000 and set(vertex["red"]) == {128}

    enlarged = photos / "enlarged"
    enlarged.mkdir()
    for i in range(9):
        Image.new("RGB", (128, 128), (i, 0, 0)).save(enlarged / f"{i}.png")
    photo_set.main(["add", str(out), str(enlarged), "ai"])
    assert Image.open(out / "colmap/images_ai/0009.png").getpixel((0, 0))[0] == 7
    (enlarged / "8.png").unlink()
    with pytest.raises(ValueError, match="8 pictures"):
        photo_set.main(["add", str(out), str(enlarged), "ai"])


def test_photos_are_reduced_like_the_upscalers_expect(photos):
    out = photos / "set"
    photo_set.main(["make", str(photos / "data"), str(out), "--set", "frames", "--size", "32"])
    first = json.loads((photos / "data/transforms_frames.json").read_text())["frames"][0]["file_path"]
    large = Image.open(photos / "data" / first).convert("RGBA")
    white = Image.new("RGBA", large.size, "white")
    white.alpha_composite(large)
    wanted = np.asarray(white.convert("RGB").resize((32, 32), Image.BICUBIC)).astype(int)
    assert abs(np.asarray(Image.open(out / "on_white/0000.png")) - wanted).max() <= 2
    np.testing.assert_array_equal(np.asarray(Image.open(out / "true/0000.png")), np.asarray(white.convert("RGB")))


def test_fewer_photos(photos):
    photo_set.main(["make", str(photos / "data"), str(photos / "few"), "--set", "frames", "--size", "32", "--every", "4"])
    few, wanted = splats.load_views(photos / "few", "frames"), splats.load_views(photos / "data", "frames", 32)
    assert len(few["color"]) == 3
    assert torch.allclose(few["viewmats"], wanted["viewmats"][::4], atol=1e-5)
    assert (few["alpha"] - wanted["alpha"][::4]).abs().mean() < 0.02


def test_close_ups_do_not_cut_off_the_starting_points(photos):
    views = splats.load_views(photos / "data", "frames", 32)
    points = fit_splat.starting_points(views, 2000, close_ups=True)
    assert points[:, 2].min() < -0.2 and points[:, 2].max() > 0.2
    assert points.norm(dim=1).max() < 0.45
    # Without the option, whatever a close-up does not show is lost.
    assert fit_splat.starting_points(views, 200)[:, 2].min() > -0.2


def test_swinir_script_keeps_size_and_order(photos, monkeypatch):
    path = ROOT / "methods/srgs/enlarge.py"
    spec = importlib.util.spec_from_file_location("srgs_enlarge", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    sizes = []

    class Model(torch.nn.Module):  # stands in for SwinIR
        def forward(self, pixels):
            sizes.append(pixels.shape[2:])
            return pixels.repeat_interleave(4, 2).repeat_interleave(4, 3)

    monkeypatch.setattr(script, "load_model", lambda source: Model())
    folder = photos / "odd/on_white"
    folder.mkdir(parents=True)
    picture = np.random.default_rng(0).integers(0, 255, (30, 35, 3), dtype=np.uint8)
    Image.fromarray(picture).save(folder / "0000.png")
    script.main([str(photos / "odd"), str(photos / "large")])
    large = np.asarray(Image.open(photos / "large/0000.png"))
    assert sizes == [(32, 40)] and large.shape == (120, 140, 3)
    np.testing.assert_array_equal(large[2::4, 2::4], picture)


def test_mixed_photos_come_from_three_distances(monkeypatch):
    """Without Blender: only the arithmetic of data/rocketbox/render.py."""
    import types

    for name in ("bpy", "mathutils"):
        module = types.ModuleType(name)
        module.Vector = None
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("rocketbox_render", ROOT / "data/rocketbox/render.py")
    render = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(render)
    face = np.array([0, -0.05, 1.65])
    directions, targets, distances = render.mixed_views(120, np.array([0, 0, 0.9]), 4.2, face)
    assert directions.shape == targets.shape == (120, 3)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)
    assert [(distances == d).sum() for d in np.unique(distances)] == [30, 30, 60]
    # What a picture shows across, at the distance of its target.
    np.testing.assert_allclose(np.unique(distances)[:2] * 2 * math.tan(render.BODY_FOV / 2), [render.HEAD, render.UPPER_BODY])
    np.testing.assert_allclose(targets[-1], face)
    assert json.dumps([list(map(float, t)) for t in targets[:1]]) == "[[0.0, 0.0, 0.9]]"
