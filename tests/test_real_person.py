"""Checks turn_splat.py, pick_frames.py, score_photos.py and the orbit workflow, without a GPU or models."""
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

os.environ["SPLAT_CPU"] = "1"
torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("gsplat")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "methods" / "orbit_splat")]
import locate_photos  # noqa: E402
import make_orbit  # noqa: E402
import pick_frames  # noqa: E402
import score_photos  # noqa: E402
import splats  # noqa: E402
import turn_splat  # noqa: E402
from PIL import Image  # noqa: E402


def random_splat(count=40, rest=15):
    torch.manual_seed(1)
    return {"means": torch.randn(count, 3) * 0.3, "scales": torch.log(torch.rand(count, 3) * 0.1 + 0.02),
            "quats": torch.randn(count, 4), "opacities": torch.randn(count), "sh0": torch.randn(count, 1, 3) * 0.5,
            "shN": torch.randn(count, rest, 3) * 0.15}


@pytest.mark.parametrize("rest", [0, 3, 8, 15])
@pytest.mark.parametrize("up", ["y", "-x"])
def test_a_turned_splat_looks_the_same_from_a_turned_camera(up, rest):
    splat, scale = random_splat(rest=rest), 2.5
    R = turn_splat.turn_upwards(up)
    turned = turn_splat.turn(splat, R, scale)
    size, focal = 48, 60.0
    K = torch.tensor([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])
    before = torch.eye(4)
    before[2, 3] = 3.0
    after = before.clone()
    after[:3, :3] = before[:3, :3] @ torch.tensor(R.T, dtype=torch.float32)
    after[:3, 3] *= scale
    a, b = (splats.render(s, m, K, size, torch.zeros(3))[0] for s, m in ((splat, before), (turned, after)))
    assert a.std() > 0.05
    assert (a - b).abs().max() < 2e-3


def test_up_becomes_z_and_the_front_faces_minus_y():
    R = turn_splat.turn_upwards("y")
    np.testing.assert_allclose(R @ [0, 1, 0], [0, 0, 1], atol=1e-9)
    np.testing.assert_allclose(R @ [0, 0, 1], [0, -1, 0], atol=1e-9)
    for name, axis in turn_splat.UP.items():
        np.testing.assert_allclose(turn_splat.turn_upwards(name) @ axis, [0, 0, 1], atol=1e-9)


def test_the_head_turn_has_the_right_sign():
    points = np.zeros((468, 3))
    # Seen in a picture, 234 is the left cheek and 454 the right one. Turned to the right, 454 is further away.
    turn = math.radians(30)
    points[454], points[234] = [math.cos(turn), 0, math.sin(turn)], [-math.cos(turn), 0, -math.sin(turn)]
    assert abs(abs(pick_frames.head_turn(points)) - 30) < 1e-6
    assert pick_frames.head_turn(points) > 0


def test_frames_are_sharp_apart_and_with_open_eyes():
    rows = [{"seconds": i / 10, "turn": (i % 100) - 50.0, "eyes": 0.05, "sharpness": 1.0} for i in range(200)]
    rows[51]["sharpness"] = 3  # 1 degree
    rows[52].update(sharpness=9, eyes=0.01)  # sharper, but blinking
    front, side, again = pick_frames.choose(rows, [0, 40, 0])
    assert front == 51 and rows[side]["turn"] == 40
    assert abs(rows[again]["seconds"] - rows[front]["seconds"]) >= 2 and abs(rows[again]["turn"]) <= 4
    with pytest.raises(SystemExit):
        pick_frames.choose(rows, [80])


def test_the_workflow_is_complete(tmp_path):
    settings = tmp_path / "pablodawson.txt"
    settings.write_text("Steps: 28\n\nOne frozen instant. Only the\ncamera moves.\n")
    prompt = make_orbit.read_prompt(settings)
    assert prompt == "One frozen instant. Only the camera moves."
    nodes = make_orbit.workflow("a.png", prompt, seed=3)
    for node in nodes.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in nodes
    assert nodes["ends"]["inputs"]["length"] % 17 == 5  # the lengths that H3 can make
    assert nodes["ends"]["inputs"]["first_frame"] == nodes["ends"]["inputs"]["last_frame"]


def test_the_right_splat_scores_higher(tmp_path, monkeypatch, capsys):
    right, wrong = random_splat(), random_splat()
    wrong["sh0"] = -wrong["sh0"]
    (tmp_path / "photos").mkdir()
    frames = []
    for i, turn in enumerate((0.0, 0.4)):
        camera = locate_photos.look(np.zeros(3), turn, 0, 3.0, 0.5, 64)
        color, alpha = locate_photos.draw(right, camera)
        color = (color - 1 + alpha[..., None]) / np.maximum(alpha[..., None], 1e-3)
        Image.fromarray(locate_photos.to_bytes(np.dstack([color, alpha])), "RGBA").save(tmp_path / f"photos/{i}.png")
        frames.append({"file_path": f"photos/{i}.png", "transform_matrix": camera.c2w().tolist(), "camera_angle_x": 0.5})
    (tmp_path / "transforms_photos.json").write_text(json.dumps({"camera_angle_x": 0.5, "w": 64, "h": 64, "frames": frames}))
    for name, splat in (("right", right), ("wrong", wrong)):
        splats.save_ply(tmp_path / f"{name}.ply", splat)

    class Pixels(torch.nn.Module):
        def forward(self, x):
            return x.flatten(1)

    monkeypatch.setitem(sys.modules, "facenet_pytorch", types.SimpleNamespace(InceptionResnetV1=lambda pretrained: Pixels()))
    monkeypatch.setattr(score_photos, "lpips_metric", lambda: lambda a, b: (a - b).abs().mean().item())
    score_photos.main([str(tmp_path), str(tmp_path / "out.jpg"), f"right={tmp_path}/right.ply", f"wrong={tmp_path}/wrong.ply",
                       "--same", str(tmp_path)])
    rows = {r.split(" | ")[0][2:]: r.split(" | ") for r in capsys.readouterr().out.splitlines()[2:]}
    assert float(rows["another real photo"][1]) == 1
    assert float(rows["right"][1]) > 0.99 > float(rows["wrong"][1])
    assert float(rows["right"][3]) > 30 > float(rows["wrong"][3])
    assert (tmp_path / "out.jpg").is_file()


def test_a_video_loses_its_background(tmp_path):
    import shutil

    import cv2

    h5py = pytest.importorskip("h5py")
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    sys.path.insert(0, str(ROOT / "methods/orbit_splat"))
    import remove_background

    mask = np.zeros((96, 128), np.uint8)
    mask[20:80, 40:90] = 1
    picture = np.where(mask[..., None] > 0, (40, 60, 200), (20, 160, 20)).astype(np.uint8)
    video = cv2.VideoWriter(str(tmp_path / "in.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (128, 96))
    for _ in range(5):
        video.write(picture)
    video.release()
    with h5py.File(tmp_path / "masks.hdf5", "w") as file:
        file["masks"] = np.stack([mask] * 5)
    remove_background.main([str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4"), "--masks", str(tmp_path / "masks.hdf5")])
    out = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    frames = [out.read()[1] for _ in range(5)]
    assert not out.read()[0]
    assert abs(frames[4][5:90:20, 5].astype(int) - 128).max() < 6  # the background is grey
    assert abs(frames[4][50, 65].astype(int) - (40, 60, 200)).max() < 14
    edge = frames[4][30:70, 34:46].astype(int)
    assert (edge[..., 1] - edge[..., [0, 2]].max(-1)).max() < 25  # and does not shine green around the edge
