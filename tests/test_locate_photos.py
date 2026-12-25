"""Checks the geometry of tools/locate_photos.py on made-up points. No face detector is needed."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ["SPLAT_CPU"] = "1"
torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
pytest.importorskip("gsplat")
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import locate_photos as lp  # noqa: E402
import splats  # noqa: E402
from test_fit_and_compare import small_splat  # noqa: E402

CENTER = np.array([0.1, -0.2, 1.6])


def tilted_camera():
    """Off-centre, rolled and close, like a photo taken by hand."""
    straight = lp.look(CENTER + [0.05, 0, -0.1], 0.6, 0.2, 1.3, 0.8, 1000)
    roll = lp.Rotation.from_rotvec([0, 0, 0.1]).as_matrix()
    return lp.Camera(roll @ straight.R, roll @ straight.t, 1400, (1000, 1400))


def face_points(count=200):
    points = np.random.default_rng(0).normal(size=(count, 3))
    return CENTER + 0.09 * points / np.linalg.norm(points, axis=1, keepdims=True)


@pytest.mark.parametrize("prior", [None, 1400 * 1.2])
def test_the_camera_is_found_despite_wrong_matches(prior):
    truth, points = tilted_camera(), face_points()
    spots = truth.project(points)
    spots[::8] += 60  # one match in eight is wrong
    found = lp.first_guess(points, spots, prior or truth.focal, truth.size, prior)
    off = np.linalg.norm(found.project(points) - truth.project(points), axis=1)
    assert off.mean() < (1 if prior is None else 6)
    if prior is None:
        assert np.linalg.norm(found.position - truth.position) < 0.01
        assert found.focal == pytest.approx(truth.focal, rel=1e-3)


def test_a_photo_can_be_turned_towards_the_head():
    camera = tilted_camera()
    aimed = camera.aimed_at(CENTER, 0.3, 256)
    assert np.allclose(aimed.position, camera.position)
    assert np.allclose(aimed.project(CENTER[None]), 128)
    assert np.isclose(np.linalg.det(aimed.R), 1)
    ones = np.c_[camera.project(face_points(5)), np.ones(5)] @ camera.map_to(aimed).T
    assert np.allclose(ones[:, :2] / ones[:, 2:], aimed.project(face_points(5)))
    # A dot in the photo lands where the camera says, and what lies outside the photo is reported.
    photo = np.zeros((1400, 1000, 3), np.float32)
    x, y = camera.project(CENTER[None])[0]
    cv2.circle(photo, (int(x), int(y)), 12, (1, 1, 1), -1)
    turned, known = lp.warp(photo, camera, aimed)
    row, column = np.array(np.nonzero(turned[..., 0] > 0.5)).mean(1)
    assert abs(row - 128) < 1.5 and abs(column - 128) < 1.5
    assert known.min() == 1
    assert lp.warp(photo, camera, camera.aimed_at(CENTER, 2.4, 64))[1].min() == 0


def test_cameras_agree_with_the_renderer(tmp_path):
    splat = small_splat()
    camera = lp.look(np.zeros(3), 0.4, 0.1, 2.5, 0.5, 64)
    picture, alpha = lp.draw(splat, camera)
    corner = splat["means"][5].numpy()  # a dot in front
    x, y = camera.project(corner[None])[0].astype(int)
    assert alpha[y, x] > 0.9
    assert np.abs(picture[y, x] - (splat["sh0"][5, 0].numpy() * 0.28209 + 0.5)).max() < 0.05
    Image.fromarray(lp.to_bytes(np.dstack([picture, alpha]))).save(tmp_path / "a.png")
    (tmp_path / "transforms_x.json").write_text(__import__("json").dumps(
        {"camera_angle_x": 0.5, "w": 64, "h": 64, "frames": [{"file_path": "a.png", "transform_matrix": camera.c2w().tolist()}]}))
    views = splats.load_views(tmp_path, "x")
    assert np.allclose(views["viewmats"][0][:3, :3], camera.R, atol=1e-5)
    assert np.allclose(views["Ks"][0], camera.K, atol=1e-3)


def test_the_surface_of_a_see_through_splat_is_found():
    """A patterned plate of five faint layers whose average lies 1 cm below the pattern it shows."""
    camera = lp.look(np.zeros(3), 0, 0, 1.5, 0.2, 128)
    step = np.linspace(-0.12, 0.12, 25)
    x, z = map(np.ravel, np.meshgrid(step, step))
    pattern = np.random.default_rng(0).uniform(-1.5, 1.5, (len(x), 1, 3))
    plate = {"means": np.c_[x, 0 * x, z], "scales": np.full((len(x), 3), math.log(0.005)),
             "quats": np.tile([1.0, 0, 0, 0], (len(x), 1)), "opacities": np.full(len(x), 1.0), "sh0": pattern,
             "shN": np.zeros((len(x), 15, 3))}
    behind = {**plate, "means": plate["means"] + [0, 0.03, 0], "scales": np.full((len(x), 3), math.log(0.02)),
              "sh0": np.zeros_like(pattern), "opacities": np.full(len(x), 4.0)}
    splat = {k: torch.tensor(np.concatenate([plate[k], behind[k]]), dtype=torch.float32) for k in plate}
    average = lp.draw(splat, camera, positions=True)[2][40:88, 40:88, 1]
    found = lp.surface(splat, camera, np.zeros(3), 0.2)[2][40:88, 40:88, 1]
    assert average.mean() > 0.005  # too deep; the pattern is at 0
    assert abs(found.mean()) < 0.4 * average.mean()


def test_the_zoom_comes_from_the_width_of_view_or_exif(tmp_path):
    image = Image.new("RGB", (3000, 4000))
    assert lp.focal_length(image) is None
    assert lp.focal_length(image, 60) == pytest.approx(1500 / math.tan(math.radians(30)))
    exif = image.getexif()
    exif.get_ifd(0x8769)[0xA405] = 26
    image.save(tmp_path / "a.jpg", exif=exif)
    again = Image.open(tmp_path / "a.jpg")
    assert lp.focal_length(again) == pytest.approx(26 / math.hypot(36, 24) * 5000)
    assert lp.focal_length(again, ignore_exif=True) is None


def test_the_cut_out_follows_the_photo_and_has_no_holes():
    size = 256
    y, x = np.indices((size, size))
    person = (x - 128) ** 2 + (y - 128) ** 2 < 70**2
    picture = np.where(person[..., None], [0.8, 0.5, 0.4], [0.1, 0.5, 0.2]).astype(np.float32)
    picture[120:128, 120:128] = [0.1, 0.5, 0.2]  # as green as the background, but inside
    alpha = cv2.GaussianBlur(((x - 131) ** 2 + (y - 128) ** 2 < 70**2).astype(np.float32), (0, 0), 3)  # slightly off
    mask = lp.cut_out(picture, alpha, 140)
    assert np.abs(mask - person).mean() < 0.01
    assert mask[120:128, 120:128].min() > 0.95


def test_lighting_is_adapted_but_detail_is_kept():
    drawing = np.full((128, 128, 3), 0.5, np.float32)
    photo = np.full((128, 128, 3), [0.7, 0.5, 0.3], np.float32)
    photo[::4] *= 0.8
    ones = np.ones((128, 128), np.float32)
    result = lp.match_colours(photo, ones, drawing, ones)
    assert np.allclose(result.mean((0, 1)), 0.5, atol=0.02)
    assert (result[1::4].mean() - result[::4].mean()) > 0.08
