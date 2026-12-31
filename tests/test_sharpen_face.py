"""Runs tools/sharpen_face.py on a tiny scene, with a stand-in for the AI image editor."""
import importlib.util
import json
import math
import os
import shlex
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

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
        assert (args.method, args.tries) == (("edgar", 1) if args.model == "edgar" else ("side_views", 2))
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


def test_small_gaussians_on_the_head(scene, monkeypatch, capsys):
    folder, run, error, calls = scene
    before = splats.load_ply(folder / "in.ply")
    center, radius = (0.0, 0.0, 0.3), 0.5  # around the four upper dots
    asked = []

    def lay_surface(splat, photos, *settings):  # the dots of this scene are too small for a surface
        asked.append((len(photos["color"]), *settings))
        layer = {k: v[-1:].repeat(30, *[1] * (v.dim() - 1)) for k, v in splat.items()}
        return {k: torch.cat([splat[k], layer[k]]) for k in splat}

    monkeypatch.setattr(sharpen_face, "lay_surface", lay_surface)
    where = ("--use", "0", "1", "2", "--center", *map(str, center), "--radius", str(radius), "--steps", "10")
    assert len(run(*where)["means"]) == 8 and not asked
    assert "shape rate 0.1\n" in capsys.readouterr().out
    result = run(*where, "--finer", "4")
    assert "shape rate 0.03\n" in capsys.readouterr().out
    assert asked[0][:2] == (3, 4.0) and asked[0][2] == pytest.approx(center) and asked[0][3] == radius
    assert len(result["means"]) == 8 + 30
    outside = (result["means"] - torch.tensor(center)).norm(dim=1) > radius
    assert torch.equal(result["means"][outside], before["means"][before["means"][:, 2] < 0])  # the body stays as it is


def test_the_body_can_come_from_another_splat(scene):
    folder, run, error, calls = scene
    before = splats.load_ply(folder / "in.ply")
    body = {**before, "sh0": before["sh0"] - 0.1, "shN": torch.full((8, 3, 3), 0.1)}  # and less detailed colours
    splats.save_ply(folder / "body.ply", body)
    center, radius = (0.0, 0.0, 0.3), 0.5  # around the four upper dots
    result = run("--use", "0", "1", "2", "--center", *map(str, center), "--radius", str(radius), "--body", str(folder / "body.ply"))
    joined = refine_splat.keep_changes_near(body, before, center, radius)
    lower = joined["means"][:, 2] < 0
    outside = (result["means"] - torch.tensor(center)).norm(dim=1) > radius
    assert lower.sum() == outside.sum() == 4 and len(outside) > 4
    for name in body:  # the body is exactly the other splat's
        assert torch.equal(result[name][outside], joined[name][lower])
    assert (result["shN"][outside][:, :3] == 0.1).all() and not result["shN"][outside][:, 3:].any()
    assert error(result) < error(joined)  # the photos improve the head
    assert not calls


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


def test_edgar_covers_the_front_and_the_photo_keeps_its_share(scene):
    folder, run, error, calls = scene
    before = error(splats.load_ply(folder / "in.ply"))
    assert error(run("--use", "0", "--distance", str(DISTANCE), "--model", "edgar")) < 0.8 * before
    assert calls == ["0000.png"]
    frames = json.loads((folder / "out_work/chosen/transforms_photos.json").read_text())["frames"]
    assert len(frames) == 27
    shares = [f["share"] for f in frames]
    assert shares[0] == pytest.approx(0.33) and sum(shares) == pytest.approx(1)
    # The views may also come from any other splat.
    other = folder / "true.ply"
    splats.save_ply(other, small_splat())
    run("--use", "0", "--distance", str(DISTANCE), "--model", "edgar", "--views-from", str(other))
    drawn, true = (pick_views.read(p) for p in (folder / "out_work/views/frames/0000.png", folder / "edited/frames/0000.png"))
    assert np.abs(drawn - true).max() < 0.02
    # By default they come from a first refit to the photo alone.
    first = splats.load_ply(folder / "out_work/photos_only.ply")
    assert error(first) < before and not torch.equal(first["means"], splats.load_ply(folder / "in.ply")["means"])
    # Every place is another one, and none is the photo's own.
    assert len({tuple(np.round(f["transform_matrix"], 4)[:3, 3]) for f in frames}) == 27
    sheet = Image.open(folder / "out_work/chosen/tries.jpg")
    assert max(sheet.size) < 2 * min(sheet.size)


def test_edgar_script_writes_one_picture_per_view(scene, monkeypatch):
    """With stand-ins for EDGAR's package, which returns its input here."""
    folder, *_ = scene
    seen = {}

    class Model(torch.nn.Linear):
        def __init__(self, **paths):
            super().__init__(1, 1)
            seen.update(paths)

        def set_eval(self):
            self.eval()

        def encode_reference(self, photo):
            seen["photo"] = photo.shape
            return photo.mean()

        def forward(self, picture, reference_features, generator):
            return picture

    def tensor(picture, reference=False, preprocessing=None):
        assert picture.mode == "RGB" and preprocessing == "application"
        return torch.tensor(np.asarray(picture) / 127.5 - 1).permute(2, 0, 1).float()

    for name, content in (("edgar", {}), ("edgar.data", {"inference_tensor": tensor}), ("edgar.model", {"EDGAR": Model})):
        module = types.ModuleType(name)
        module.__dict__.update(content)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "methods/edgar/sharpen.py"
    spec = importlib.util.spec_from_file_location("edgar_sharpen", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.main([str(folder / "film"), str(folder / "data/closeup/0000.png"), str(folder / "made"), "--seeds", "2"])
    made = sorted(p.name for p in (folder / "made").iterdir())
    assert made == [f"{i:04d}_{seed}.png" for i in range(6) for seed in range(2)]
    drawn = pick_views.read(folder / "film/frames/0003.png")  # on white, like what the model was given
    assert np.abs(pick_views.read(folder / "made/0003_1.png") - drawn).max() < 0.01
    assert seen["photo"] == (1, 3, SIZE, SIZE) and str(seen["checkpoint"]).endswith("edgar_exp6.pt")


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
    (["--use", "0", "--distance", "2", "--ai-python", "missing"], "methods/side_views/setup.sh"),
    (["--use", "0", "--distance", "2", "--model", "edgar", "--ai-python", "missing"], "methods/edgar/setup.sh"),
    (["--use", "0", "--distance", "2", "--model", "edgar", "--start", "0.9"], "blurry view"),
    (["--use", "0", "1", "--views-from", "x.ply"], "--side-views ai"),
    (["--use", "0", "--distance", "2", "--views-from", "x.ply"], "x.ply is not found"),
    (["--use", "0", "1", "--body", "x.ply"], "x.ply is not found"),
    (["--use", "0", "--distance", "2", "--real-share", "1.5"], "between 0 and 1"),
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


def test_a_seed_gives_other_tries_and_another_refit(scene, monkeypatch):
    folder, run, error, calls = scene
    first, same, other = (run("--use", "0", "1", "2", "--seed", seed)["means"] for seed in "001")
    assert torch.equal(first, same) and not (first.shape == other.shape and torch.equal(first, other))
    monkeypatch.undo()
    commands = []
    monkeypatch.setattr(sharpen_face.subprocess, "run", lambda command, check: commands.append(command))
    for seed in "01":
        args = sharpen_face.options([str(folder / "in.ply"), "out.ply", "--photos", str(folder / "data/closeup"), "--use", "0",
                                     "--distance", "1", "--seed", seed, "--ai-python", sys.executable])
        sharpen_face.run_editor(args, "views", "photo", "tries")
    assert [c[c.index("--first-seed") + 1] for c in commands] == ["0", "2"]  # two tries each, none made twice


def test_the_commands_in_the_readme_are_valid(tmp_path, monkeypatch):
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    commands = [shlex.split(line) for line in text.splitlines() if line.startswith("python tools/sharpen_face.py ")]
    ways = {c[3]: sharpen_face_options(c, tmp_path, monkeypatch) for c in commands}
    got = {name: (w.side_views, w.model if w.side_views == "ai" else None, w.views_from, len(w.photos))
           for name, w in ways.items()}
    assert got["one_photo.ply"] == ("real", None, None, 1)
    assert got["edgar.ply"] == ("ai", "edgar", "photos", 1)
    assert got["qwen.ply"] == ("ai", "qwen", "input", 1)
    assert got["qwen_edgar.ply"] == ("ai", "edgar", "qwen.ply", 1)
    assert got["three_photos.ply"] == ("real", None, None, 3)
    assert got["three_edgar.ply"] == ("ai", "edgar", "photos", 3)
    assert got["two_photos.ply"] == ("ai", "qwen", "input", 2)


def sharpen_face_options(command, folder, monkeypatch):
    """What the tool makes of a command, with empty stand-ins for all the files that it names."""
    monkeypatch.chdir(folder)
    (folder / "frames").mkdir(exist_ok=True)
    for name in ("front.jpg", "left.jpg", "right.jpg", "finer.ply", "person.ply", "qwen.ply", "frames/*.png"):
        (folder / name).touch()
    return sharpen_face.options([*command[2:], "--ai-python", sys.executable])
