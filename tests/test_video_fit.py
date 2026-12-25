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

    turns, offsets = turning.rough_turns(splat, person, small, film(small), count=36)
    assert np.abs(turns - true_turns).max() <= 12
    i, target = 3, film(large)[3]
    found, _ = turning.align(splat, person, turns[i], torch.zeros(12), [(large, target)], blurs=(0.1, 0))
    points, quats = splat["means"], splat["quats"]
    ours, true = (person.move(t, p, points, quats)[0] for t, p in ((turns[i], found), (true_turns[i], poses[i])))
    start = person.move(turns[i], torch.zeros(12), points, quats)[0]
    assert (ours - true).norm(dim=1).mean() < 0.35 * (start - true).norm(dim=1).mean()


def test_the_fit_improves_and_holds_the_first_pose(person):
    import fit_video

    truth = doll(300)
    start = {k: v.clone() for k, v in truth.items()}
    start["sh0"] = start["sh0"] - 0.25
    start["means"] = start["means"] + 0.01 * torch.randn(start["means"].shape, generator=torch.Generator().manual_seed(2))
    view = turning.View(CAMERA, (0, 0, 100, 100), 24)
    turns = np.arange(6) * 60.0
    poses = torch.zeros(6, 12)
    with torch.no_grad():
        frames = torch.stack([torch.cat(view.draw(truth, person, t, p, torch.zeros(3))[:2], -1) for t, p in zip(turns, poses)])

    def mismatch(splat, poses):
        with torch.no_grad():
            return np.mean([(view.draw(splat, person, t, p, torch.zeros(3))[0] - f[..., :3]).abs().mean().item()
                            for t, p, f in zip(turns, poses, frames)])

    def place(now, poses):
        return fit_video.place_frames(now, person, turns, poses, (view,), ((frames * 255).byte(),))

    result, moved = fit_video.train(fit_video.with_harmonics(start, 1), person, turns, poses, (view, view),
                                    ((frames * 255).byte(),) * 2, 120, place, (0.5,), log_every=1000)
    assert mismatch(result, moved) < 0.5 * mismatch(start, poses)
    assert (moved[0] == 0).all() and result["shN"].shape[1] == 3


def test_motion_is_saved_and_read_between_frames(person, tmp_path):
    class Rows:
        rows = [{"file": "a", "seconds": 0.0, "kept": False}, {"file": "b", "seconds": 2.0, "kept": False}]

    poses = torch.zeros(2, 12)
    poses[1] = 0.4
    turning.save_motion(tmp_path / "m.json", CAMERA, person, [[0, 0, 9, 9]] * 2, Rows, np.array([0.0, 40.0]), poses)
    info = turning.load_motion(tmp_path / "m.json")
    turn, pose = turning.between(0.5, info["seconds"], info["turns"], info["poses"])
    assert turn == 10 and torch.allclose(pose, torch.full((12,), 0.1))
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
    rows = [{"name": "a", "group": g, "likeness": like, "psnr": 20.0, "lpips": 0.1} for g, like in (("front", 0.9), ("back", None))]
    assert score_video.table(rows).splitlines()[-1] == "| a | 0.900 | 20.0 | 20.0 | 0.100 | 0.100 |"


def test_the_accuracy_report_knows_the_signs():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from turning_accuracy import errors

    pose = [0, 0, math.radians(5), 0.01, 0, 0, 0, 0, math.radians(12), 0, 0, 0]
    truth = {"4": {"turn": 95.0, "head": 107.0, "sway": [0.01, 0, 0]}, "8": {"turn": 358.0, "head": 0.0, "sway": [0, 0, 0]}}
    rows = [{"frame": 4, "turn": 90.0, "pose": pose}, {"frame": 8, "turn": 0.0, "pose": [0] * 12}]
    np.testing.assert_allclose(errors(truth, {"axis": [0, 0, 1], "frames": rows}), [[0, 0, 0], [2, 0, 0]], atol=1e-6)
