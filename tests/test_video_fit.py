"""Checks the fit to a turning person on a tiny scene, with the CPU renderer."""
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
pytest.importorskip("scipy")
pytest.importorskip("gsplat")
from scipy.spatial.transform import Rotation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import splats  # noqa: E402
import turning  # noqa: E402

CAMERA = {"rotation": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], "shift": [0, 1.3, 3], "focal": 100.0, "size": [100, 100]}


def doll(count=500, seed=0):
    """A coloured body with a head on top, different from every side."""
    generator = torch.Generator().manual_seed(seed)
    d = torch.nn.functional.normalize(torch.randn(count, 3, generator=generator), dim=1)
    head = torch.arange(count) % 3 == 0
    means = torch.where(head[:, None], d * torch.tensor([0.15, 0.2, 0.2]) + torch.tensor([0, 0, 1.75]),
                        d * torch.tensor([0.35, 0.2, 0.5]) + torch.tensor([0, 0, 1.1]))
    turn = torch.atan2(d[:, 0], -d[:, 1])
    color = torch.stack([0.5 + 0.4 * torch.sin(turn), 0.5 + 0.4 * torch.cos(turn), torch.where(d[:, 2] > 0, 0.8, 0.2)], 1)
    return {"means": means, "quats": torch.tensor([[1.0, 0, 0, 0]]).repeat(count, 1),
            "scales": torch.full((count, 3), math.log(0.05)), "opacities": torch.full((count,), 2.0),
            "sh0": ((color - 0.5) / turning.SH0)[:, None], "shN": torch.zeros(count, 0, 3)}


@pytest.fixture(scope="module")
def person():
    return turning.Person([0, 0, 1.2], [0, 0, 1.55], 0.02)


def test_quaternions_agree_with_scipy():
    a, b, p = (torch.randn(20, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(i)) for i in range(3))
    q = turning.times(turning.quaternion(a), turning.quaternion(b))
    expected = (Rotation.from_rotvec(a.numpy()) * Rotation.from_rotvec(b.numpy())).apply(p.numpy())
    np.testing.assert_allclose(turning.rotate(q, p).numpy(), expected, atol=1e-6)
    zero = torch.zeros(3, requires_grad=True)
    turning.quaternion(zero).sum().backward()
    assert torch.isfinite(zero.grad).all()


def test_only_the_head_follows_the_head(person):
    points = torch.tensor([[0.1, 0, 1.0], [0.1, 0, 2.0]])
    pose = torch.zeros(12)
    pose[8] = math.radians(90)
    moved, _, _ = person.move(0.0, pose, points, torch.tensor([[1.0, 0, 0, 0]]).repeat(2, 1))
    np.testing.assert_allclose(moved.numpy(), [[0.1, 0, 1.0], [0, 0.1, 2.0]], atol=1e-4)


def test_shading_stays_with_the_room(person):
    """A surface that is bright from its left side must become bright when the person turns that side to the camera."""
    splat = doll(60)
    splat["shN"] = torch.zeros(60, 3, 3)
    splat["shN"][:, 2] = 0.8  # one of the three directions
    view = turning.View(CAMERA, (0, 0, 100, 100), 32)
    pictures = [view.draw(splat, person, turn, torch.zeros(12), torch.zeros(3))[0] for turn in (0.0, 90.0, 180.0, 270.0)]
    # The same as walking the camera around the person who stands still, up to where the camera then is.
    for turn, picture in zip((0, 90, 180, 270), pictures):
        around = np.eye(4)
        around[:3, :3] = Rotation.from_euler("z", turn, degrees=True).as_matrix()
        viewmat = view.viewmat @ torch.tensor(around, dtype=torch.float32)
        expected = splats.render(splat, viewmat, view.K, 32, torch.zeros(3))[0]
        assert (picture - expected).abs().max() < 2e-3


def test_finer_drawings_are_averaged(person):
    splat, view = doll(100), turning.View(CAMERA, (0, 0, 100, 100), 20)
    fine = view.drawn_finer(4)
    assert fine.finer == 4 and view.finer == 1 and view.drawn_finer(4, limit=50).finer == 2 and view.drawn_finer(4, 10).finer == 1
    large = turning.View(CAMERA, (0, 0, 100, 100), 80)
    black = torch.zeros(3)
    ours, coverage, info = fine.draw(splat, person, 30.0, torch.zeros(12), black)
    wanted = large.draw(splat, person, 30.0, torch.zeros(12), black)[0]
    assert ours.shape == (20, 20, 3) and coverage.shape == (20, 20, 1) and fine.wider(0, 0, 2).height == 40
    assert torch.allclose(ours, wanted.reshape(20, 4, 20, 4, 3).mean((1, 3)), atol=1e-4)


def test_the_turn_and_the_pose_are_found(person):
    splat = doll()
    small, large = (turning.View(CAMERA, (0, 0, 100, 100), h) for h in (32, 48))
    true_turns = [0, 20, 70, 130, 185, 240, 300, 345, 360]
    poses = torch.randn(9, 12, generator=torch.Generator().manual_seed(1)) * 0.03
    poses[:, 9:] *= 0.2  # the neck holds the head
    poses[:, 8] += math.radians(10)
    poses[0] = 0
    black = torch.zeros(3)

    def film(view):
        with torch.no_grad():
            return [torch.cat(view.draw(splat, person, t, p, black)[:2], -1) for t, p in zip(true_turns, poses)]

    ways = turning.rough_ways(splat, person, small, film(small), count=36, finer=1)
    assert np.abs(ways[:, 0].numpy() - true_turns).max() <= 12 and (ways[:, 1] == 0).all()
    i, target = 3, film(large)[3]
    found, _ = turning.align(splat, person, ways[i], torch.zeros(12), [(large, target)], blurs=(0.1, 0))
    points, quats = splat["means"], splat["quats"]
    ours, true = (person.move(w, p, points, quats)[0] for w, p in ((ways[i], found), (true_turns[i], poses[i])))
    start = person.move(ways[i], torch.zeros(12), points, quats)[0]
    assert (ours - true).norm(dim=1).mean() < 0.35 * (start - true).norm(dim=1).mean()


@pytest.mark.parametrize("finer", [1, 2])
def test_the_fit_improves_and_holds_the_first_pose(person, finer):
    import fit_video

    truth = doll(300)
    start = {k: v.clone() for k, v in truth.items()}
    start["sh0"] = start["sh0"] - 0.25
    start["means"] = start["means"] + 0.01 * torch.randn(start["means"].shape, generator=torch.Generator().manual_seed(2))
    view = turning.View(CAMERA, (0, 0, 100, 100), 24).drawn_finer(finer)
    turns, views = torch.arange(6)[:, None] * torch.tensor([60.0, 0, 0, 0, 0]), [view] * 6
    poses = torch.zeros(6, 12)
    with torch.no_grad():
        frames = torch.stack([torch.cat(view.draw(truth, person, t, p, torch.zeros(3))[:2], -1) for t, p in zip(turns, poses)])

    def mismatch(splat, poses):
        with torch.no_grad():
            return np.mean([(view.draw(splat, person, t, p, torch.zeros(3))[0] - f[..., :3]).abs().mean().item()
                            for t, p, f in zip(turns, poses, frames)])

    def place(now, ways, poses):
        return fit_video.place_frames(now, person, ways, poses, (views,), ((frames * 255).byte(),))

    result, _, moved = fit_video.train(fit_video.with_harmonics(start, 1), person, turns, poses, (views, list(views)),
                                       ((frames * 255).byte(),) * 2, 120, place, (0.5,), log_every=1000)
    assert mismatch(result, moved) < 0.5 * mismatch(start, poses)
    assert (moved[0] == 0).all() and result["shN"].shape[1] == 3


def test_motion_is_saved_and_read_between_frames(person, tmp_path):
    class Rows:
        rows = [{"file": "a", "seconds": 0.0, "kept": False}, {"file": "b", "seconds": 2.0, "kept": False}]

    poses = torch.zeros(2, 12)
    poses[1] = 0.4
    ways = torch.tensor([[0.0, 0, 0, 0, 0], [40, 20, 0.4, 0, 0]])
    turning.save_motion(tmp_path / "m.json", CAMERA, person, [0, 0, 9, 9], [0, 0, 1.7, 0.2], Rows, ways, poses)
    info = turning.load_motion(tmp_path / "m.json")
    way, pose = turning.between(0.5, info["seconds"], info["ways"], info["poses"])
    assert torch.allclose(way, torch.tensor([10, 5, 0.1, 0, 0])) and torch.allclose(pose, torch.full((12,), 0.1))
    assert json.loads((tmp_path / "m.json").read_text())["camera"] == CAMERA


def test_frames_are_sharp_and_away_from_kept_ones():
    import video_frames

    sharpness = [1.0 + (n % 4 == 1) for n in range(100)]
    eyes = [0.05] * 40 + [None] * 40 + [0.05] * 20
    sharpness[21], eyes[21] = 9, 0.01  # sharp, but blinking
    used, kept = video_frames.choose(sharpness, eyes, 4, first=0, keep=[50], keep_every=6)
    assert used[0] == 0 and 21 not in used and 50 in kept and len(kept) > 2
    assert all(abs(u - k) >= 4 for u in used for k in kept)
    assert np.mean([sharpness[n] for n in used[1:]]) > 1.8


def test_scores_are_grouped_by_side():
    import score_video

    assert [score_video.group_of(t) for t in (0, 345, 90, 270, 180, -170)] == ["front", "front", "side", "side", "back", "back"]
    assert score_video.group_of(180, 40) == "above" and score_video.group_of(0, 10) == "front"
    rows = [{"name": "a", "group": g, "likeness": like, "psnr": 20.0, "lpips": 0.1} for g, like in (("front", 0.9), ("back", None))]
    assert score_video.averaged(torch.arange(16.0).reshape(4, 4, 1), 2)[..., 0].tolist() == [[2.5, 4.5], [10.5, 12.5]]
    assert score_video.table(rows).splitlines()[-1] == "| a | 0.900 | 20.0 | 20.0 | 0.100 | 0.100 |"


def test_the_accuracy_report_knows_the_signs():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from turning_accuracy import errors

    def moved(turn, shift=(0, 0, 0)):
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = Rotation.from_euler("z", turn, degrees=True).as_matrix(), shift
        return matrix.tolist()

    pose = [0, 0, math.radians(5), 0.01, 0, 0, 0, 0, math.radians(12), 0, 0, 0]
    truth = {"4": {"turn": 95.0, "head": 107.0, "movement": moved(95, [0.01, 0, 0])}, "8": {"turn": 358.0, "head": 0.0, "movement": moved(358)}}
    rows = [{"frame": 4, "turn": 90.0, "height": 0, "shift": [0, 0, 0], "pose": pose},
            {"frame": 8, "turn": 0.0, "height": 0, "shift": [0, 0, 0], "pose": [0] * 12}]
    found = errors(truth, {"axis": [0, 0, 1], "neck": [0, 0, 1.5], "softness": 0.02, "right": [1, 0, 0], "moving_camera": False, "frames": rows})
    np.testing.assert_allclose(found, [[0, 0, 0, 0], [2, 0, 0, 0]], atol=2e-3)


def camera_above(height, distance=3.0, roll=0.0, aside=0.0):
    """World to camera (OpenCV), looking at the chest from so many degrees above."""
    e = math.radians(height)
    ahead = np.array([0, math.cos(e), -math.sin(e)])
    right = np.array([1.0, 0, 0])
    R = Rotation.from_euler("z", roll, degrees=True).as_matrix() @ np.stack([right, np.cross(ahead, right), ahead])
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = R, -R @ (np.array([aside, 0, 1.3]) - distance * ahead)
    return matrix


def test_a_raised_camera_is_the_same_as_a_person_who_leans(person):
    """What the fit draws from the first camera must be what a camera above really sees."""
    splat, view = doll(), turning.View(CAMERA, (0, 0, 100, 100), 64)
    turned = np.eye(4)
    turned[:3, :3] = Rotation.from_euler("z", 200, degrees=True).as_matrix()
    above = camera_above(35, 2.4, roll=4, aside=0.05) @ turned
    movement = np.linalg.inv(camera_above(0)) @ above
    way, pose = person.way_from(movement)
    assert abs(way[0] % 360 - 200) < 3 and abs(way[1] - 35) < 0.5 and pose[:3].norm() < math.radians(5)
    ours = view.draw(splat, person, way, pose, torch.zeros(3))[0]
    expected = splats.render(splat, torch.tensor(above, dtype=torch.float32), view.K, 64, torch.zeros(3))[0]
    assert (ours - expected).abs().max() < 2e-3 and expected.max() > 0.5


def test_settling_changes_nothing(person):
    way, pose = torch.tensor([400.0, 30, 0.1, -0.2, 0.3]), torch.randn(12, generator=torch.Generator().manual_seed(3)) * 0.1
    points, quats = doll(50)["means"], doll(50)["quats"]
    settled, rest = person.settle(way, pose)
    for before, after in zip(person.move(way, pose, points, quats)[:2], person.move(settled, rest, points, quats)[:2]):
        np.testing.assert_allclose(before.numpy(), after.numpy(), atol=2e-5)
    assert abs(settled[0] - 400) < 15 and rest[:3].norm() < pose[:3].norm() and (rest[3:6] == 0).all()


def test_a_rising_camera_is_found():
    """The camera goes up by 50 degrees, comes nearer and shakes a little, while the person turns once."""
    import fit_video

    person = turning.Person([0, 0, 1.2], [0, 0, 1.55], 0.02, moving_camera=True)
    splat, count, targets = doll(250), 9, []
    small, middle = (turning.View(CAMERA, (0, 0, 100, 100), h) for h in (24, 40))
    truth = []
    for i in range(count):
        turned = np.eye(4)
        turned[:3, :3] = Rotation.from_euler("z", 45 * i, degrees=True).as_matrix()
        shake = math.sin(2.0 * i)
        camera = camera_above(50 * i / (count - 1), 3 - 0.7 * i / (count - 1), 2 * shake, 0.04 * shake)
        truth.append(person.way_from(np.linalg.inv(camera_above(0)) @ camera @ turned))
    for view in (small, middle):
        with torch.no_grad():
            pictures = [torch.cat(view.draw(splat, person, *t, torch.zeros(3))[:2], -1) for t in truth]
        targets.append((torch.stack(pictures).clamp(0, 1) * 255).byte())
    rough = turning.rough_ways(splat, person, small, targets[0].float() / 255, 24, range(0, 61, 20), (1, 1.25), finer=1)
    ways, poses, _ = fit_video.place_frames(splat, person, rough, torch.zeros(count, 12), ([middle] * count,), targets[1:], (0.06, 0), head=False)
    true_ways = torch.stack([w for w, _ in truth])
    off = (ways - true_ways).abs()
    off[:, 0] = (off[:, 0] + 180) % 360 - 180
    assert off[:, 0].abs().max() < 4 and off[:, 1].max() < 4 and off[:, 2:].max() < 0.1
    assert (ways[0] == 0).all() and (poses[0] == 0).all()
    assert abs(ways[-1, 0] - 360) < 4  # the turns add up


def test_the_head_box_follows_the_head(person):
    ways = torch.tensor([[0.0, 0, 0, 0, 0], [180, 40, 0, -0.8, 0.1], [90, 0, 1.4, 0, 0]])
    views = turning.head_views(CAMERA, person, [0, 0, 1.75, 0.25], ways, torch.zeros(3, 12), CAMERA["size"], 40)
    assert {(v.width, v.height) for v in views} == {(views[0].width, views[0].height)}
    for view, way in zip(views[:2], ways):
        point = view.viewmat[:3, :3] @ person.move(way, torch.zeros(12), torch.tensor([[0, 0, 1.75]]), torch.tensor([[1.0, 0, 0, 0]]))[0][0] + view.viewmat[:3, 3]
        x, y, _ = view.K @ (point / point[2])
        assert abs(x - view.width / 2) < 2 and abs(y - view.height / 2) < 2
    assert views[2].box[2] <= 100  # stays in the picture at its edge
