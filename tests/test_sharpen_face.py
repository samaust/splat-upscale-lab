"""Runs tools/sharpen_face.py on a tiny scene, with a stand-in for the AI image editor."""
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ["SPLAT_CPU"] = "1"
torch = pytest.importorskip("torch")
pytest.importorskip("gsplat")
pytest.importorskip("cv2")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import orbit_frames  # noqa: E402
import pick_views  # noqa: E402
import refine_splat  # noqa: E402
import sharpen_face  # noqa: E402
import side_views  # noqa: E402
import splats  # noqa: E402
from test_fit_and_compare import small_splat  # noqa: E402

FOV, SIZE, DISTANCE = math.radians(30), 128, 2.5
TURNS = [(0, 0), (-45, 0), (45, 0)]


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """A blurred splat, three photos of the true one, and an editor that returns true pictures."""
    truth = small_splat()
    front = orbit_frames.orbit(np.zeros(3), DISTANCE, 1, 1, 0, 0)[0]
    cameras = [side_views.turned(front, *turn, DISTANCE) for turn in TURNS]
    orbit_frames.film(truth, tmp_path / "data", cameras, FOV, SIZE)
    (tmp_path / "data/frames").rename(tmp_path / "data/closeup")
    info = json.loads((tmp_path / "data/transforms_frames.json").read_text().replace("frames/", "closeup/"))
    (tmp_path / "data/transforms_closeup.json").write_text(json.dumps(info))
    splats.save_ply(tmp_path / "in.ply", {**truth, "scales": truth["scales"] + 0.5})
    orbit_frames.film(truth, tmp_path / "film", orbit_frames.orbit(np.zeros(3), DISTANCE, 6, 1, -20, 30), FOV, 16)
    calls = []

    def editor(args, views, photo, out_dir):
        calls.append(Path(photo).name)
        drawn = json.loads((Path(views) / "transforms_frames.json").read_text())["frames"]
        cameras = [np.array(f["transform_matrix"]) for f in drawn]
        orbit_frames.film(truth, tmp_path / "edited", cameras, FOV, SIZE)
        Path(out_dir).mkdir(parents=True)
        for f in drawn:
            stem = Path(f["file_path"]).stem
            shutil.copy(tmp_path / f"edited/frames/{stem}.png", Path(out_dir) / f"{stem}_0.png")

    monkeypatch.setattr(sharpen_face, "run_editor", editor)
    monkeypatch.setattr(pick_views, "likeness_scorer", lambda: lambda a, b: -float(np.abs(a - b).mean()))

    def run(*extra):
        sharpen_face.main([str(tmp_path / "in.ply"), str(tmp_path / "out.ply"), "--photos", str(tmp_path / "data/closeup"),
                           "--film", str(tmp_path / "film"), "--resolution", "64", "--steps", "60", "--radius", "2",
                           "--perceptual-weight", "0", "--ai-python", sys.executable, *extra])
        return splats.load_ply(tmp_path / "out.ply")

    photos = refine_splat.load_photos(tmp_path / "data/closeup")

    def error(splat):
        with torch.no_grad():
            pictures = [splats.render(splat, v, photos["K"], SIZE, torch.ones(3))[0] for v in photos["viewmats"]]
        return (torch.stack(pictures) - (photos["color"] + 1 - photos["alpha"])).abs().mean().item()

    return tmp_path, run, error, calls


def chosen_cameras(folder):
    info = json.loads((folder / "out_work/chosen/transforms_photos.json").read_text())
    return [np.array(f["transform_matrix"]) for f in info["frames"]]


def test_three_real_photos(scene):
    folder, run, error, calls = scene
    before = error(splats.load_ply(folder / "in.ply"))
    assert error(run("--use", "0", "1", "2", "--shape-rate", "1")) < 0.8 * before
    assert not calls  # no AI involved


def test_one_photo_gets_ai_side_views(scene):
    folder, run, error, calls = scene
    before = error(splats.load_ply(folder / "in.ply"))
    sharpened = run("--use", "0", "--distance", str(DISTANCE), "--shape-rate", "1")
    assert error(sharpened) < 0.8 * before
    assert calls == ["0000.png"]
    real = json.loads((folder / "data/transforms_closeup.json").read_text())["frames"]
    for made, wanted in zip(chosen_cameras(folder), real, strict=True):  # the default turns are the real side photos
        assert np.allclose(made, wanted["transform_matrix"], atol=1e-5)
    run("--use", "0", "--distance", str(DISTANCE), "--reuse-views")
    assert len(calls) == 1


def test_ai_fills_in_one_missing_side(scene):
    folder, run, _, calls = scene
    run("--use", "0", "1", "--side-views", "ai", "--turn", "45", "0")
    assert calls == ["0000.png"]
    assert len(chosen_cameras(folder)) == 3
    assert len(list((folder / "out_work/chosen/photos").glob("*.png"))) == 3


def test_one_photo_without_ai(scene):
    _, run, _, calls = scene
    run("--use", "0", "--distance", str(DISTANCE), "--side-views", "real")
    assert not calls


@pytest.mark.parametrize("extra, message", [
    (["--use", "0"], "--distance"),
    (["--use", "0", "7"], "from 0 to 2"),
    (["--use", "0", "1", "--turn", "45", "0"], "--side-views ai"),
    (["--use", "0", "--distance", "2", "--correct-cameras"], "real photos only"),
    (["--use", "0", "--distance", "2", "--ai-python", "missing"], "setup.sh"),
])
def test_wrong_options_are_explained(scene, capsys, extra, message):
    _, run, _, _ = scene
    with pytest.raises(SystemExit):
        run(*extra)
    assert message in capsys.readouterr().err


def test_stops_when_every_ai_view_changed_the_pose(scene, monkeypatch):
    folder, run, _, _ = scene
    monkeypatch.setattr(pick_views, "align", lambda picture, drawing: (picture, float("inf")))
    with pytest.raises(SystemExit, match="No usable AI view"):
        run("--use", "0", "--distance", str(DISTANCE))
    assert not (folder / "out.ply").exists()


def test_a_folder_can_state_the_head_and_a_zoom_per_photo(scene):
    folder, run, error, _ = scene
    cameras = folder / "data/transforms_closeup.json"
    info = json.loads(cameras.read_text())
    before = error(splats.load_ply(folder / "in.ply"))
    # The set's own zoom is wrong here; only the ones of the photos are right.
    frames = [{**f, "camera_angle_x": info["camera_angle_x"]} for f in info["frames"]]
    cameras.write_text(json.dumps({**info, "camera_angle_x": 1.0, "head": [0, 0, 0], "face_height": 1, "frames": frames}))
    assert error(run("--use", "0", "--shape-rate", "1")) < 0.8 * before
