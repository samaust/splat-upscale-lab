"""Checks methods/multi_orbit, tools/fit_clips.py and tools/align_splat.py without a GPU, ComfyUI or COLMAP."""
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
sys.path[:0] = [str(ROOT / d) for d in ("tools", "tests", "methods/orbit_splat", "methods/multi_orbit")]
import align_splat  # noqa: E402
import clip_paths  # noqa: E402
import find_cameras  # noqa: E402
import fit_clips  # noqa: E402
import make_clips  # noqa: E402
import prompts  # noqa: E402
import splats  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

CAPTION = """<Subject 1> is shown in <Picture 1>, <Picture 2>, and <Picture 3>. It stays.
Keep the light of <Picture 1>, <Picture 2> and <Picture 3>.
<Picture 1> ([Shot 1] first frame): kept.
<Picture 2> ([Shot 1] keyframe at 1.708333 seconds): kept.
<Picture 3> ([Shot 1] keyframe at 3.416667 seconds): kept.

All four milestones below belong together.
At 0.000000 seconds (zero-based frame 0), the camera has advanced 0 degrees clockwise from its starting azimuth; the viewpoint corresponds to <Picture 1>.
At 1.708333 seconds (zero-based frame 41), the camera has advanced 120 degrees clockwise from its starting azimuth; the viewpoint corresponds to <Picture 2>.
At 3.416667 seconds (zero-based frame 82), the camera has advanced 240 degrees clockwise from its starting azimuth; the viewpoint corresponds to <Picture 3>.
At 5.125000 seconds (zero-based frame 123), the camera has advanced 360 degrees clockwise from its starting azimuth; the viewpoint corresponds to <Picture 1>.

The end."""


def camera(turn, height, distance=3.0):
    """World to camera (OpenCV) on a planned path around the origin."""
    matrix = np.eye(4)
    matrix[:3, :3] = clip_paths.camera_axes(turn, height)
    matrix[2, 3] = distance
    return matrix


def test_the_prompt_names_each_picture_where_the_camera_passes_it():
    assert prompts.orbit_prompt(CAPTION, (0, 120, 240)) == CAPTION
    four = prompts.orbit_prompt(CAPTION, (0, 90, 180, 270))
    assert "<Picture 1>, <Picture 2>, <Picture 3>, and <Picture 4>." in four and "All five milestones" in four
    assert "<Picture 4> ([Shot 1] keyframe at 3.833333 seconds)" in four
    assert "At 1.291667 seconds (zero-based frame 31), the camera has advanced 90.7 degrees" in four and "120 degrees" not in four
    one = prompts.orbit_prompt(CAPTION, (0,))
    assert "<Picture 2>" not in one and "240 degrees clockwise from its starting azimuth.\n" in one
    assert "181.5 degrees" in prompts.orbit_prompt(CAPTION, (0, 180))
    with pytest.raises(SystemExit):
        prompts.orbit_prompt("another text", (0,))


def test_the_clips_start_from_the_right_frames(tmp_path):
    assert make_clips.references("orbit", 4, "orbit") == [("picture", t) for t in (0, 90, 180, 270)]
    assert make_clips.references("rise_090", 1, "orbit") == [("orbit", 90), ("orbit", 0), ("orbit", 270)]
    assert make_clips.references("rise_000", 4, "pictures") == [("picture", 0), ("picture", 270), ("picture", 180)]
    nodes = make_clips.workflow(["a.png", "b.png"], "text", "lora", 1, "name")
    for node in nodes.values():
        assert all(value[0] in nodes for value in node["inputs"].values() if isinstance(value, list))
    assert nodes["start"]["inputs"]["length"] % 17 == 5 and "ref_images.ref_image_1" in nodes["start"]["inputs"]
    rows = make_clips.list_frames(tmp_path, 2, -30)
    assert len({r["file"] for r in rows}) == len(rows) and min(r["height"] for r in rows) >= -30
    assert max(r["height"] for r in rows) > 85


def test_a_square_picture_is_cut_and_gets_a_grey_background(tmp_path):
    pixels = np.zeros((64, 64, 4), np.uint8)
    pixels[20:40, 28:36] = (200, 0, 0, 255)
    Image.fromarray(pixels, "RGBA").save(tmp_path / "in.png")
    made = np.asarray(Image.open(make_clips.on_grey(tmp_path / "in.png", tmp_path / "out.png", (48, 64))))
    assert made.shape == (64, 48, 3) and (made[0, 0] == 128).all() and made[30, 24, 0] == 200
    with pytest.raises(SystemExit):
        Image.new("RGBA", (64, 40)).save(tmp_path / "wide.png")
        make_clips.on_grey(tmp_path / "wide.png", tmp_path / "out.png", (48, 64))


def test_planned_places():
    for turn, height in ((0, 0), (90, 40), (200, 90), (300, -60)):
        right, down, forward = map(np.array, clip_paths.camera_axes(turn, height))
        np.testing.assert_allclose(np.cross(right, down), forward, atol=1e-9)
        np.testing.assert_allclose(forward, -np.array(clip_paths.direction(turn, height)), atol=1e-9)
        assert height == 90 or down[2] < 0
    assert clip_paths.planned("rise_180", 37) == (pytest.approx(181.46, abs=0.01), 90)
    assert clip_paths.apart((0, 90), (123, 90)) == pytest.approx(0, abs=1e-5)


def test_cameras_are_turned_upright_and_scaled():
    """COLMAP's answer has any size, place and direction. The clips also miss their planned path a little."""
    rows, placed, R = [], {}, Rotation.from_euler("xyz", [70, -30, 140], degrees=True).as_matrix()
    for clip in ("orbit", "rise_090"):
        for frame in range(0, 124, 6):
            turn, height = clip_paths.planned(clip, frame)
            mask = np.zeros((100, 80), np.uint8)
            mask[20:80, 30:50] = 255
            rows.append({"clip": clip, "frame": frame, "turn": turn, "height": height, "mask": mask})
            true = camera(turn, 0.9 * height)
            moved = np.eye(4)
            moved[:3, :3] = true[:3, :3] @ R.T
            moved[:3, 3] = 5.0 * true[:3, 3] - moved[:3, :3] @ np.array([3.0, -8, 1])
            placed[len(rows) - 1] = moved, 100.0
    counts = find_cameras.check(rows, placed)
    found = find_cameras.upright(rows, placed, 1.8)
    for i, row in enumerate(rows):
        assert clip_paths.apart(find_cameras.seen_from(found[i][0]), (row["turn"], 0.9 * row["height"])) < 0.01
        assert np.linalg.norm(found[i][0][:3, 3]) == pytest.approx(3.0, abs=1e-6)  # 60 pixels of 100 at 1.8 m
    assert "rise_090" in find_cameras.report(rows, found, counts, 0.5)
    with pytest.raises(SystemExit, match="rise_090"):
        find_cameras.check(rows, {i: p for i, p in placed.items() if rows[i]["clip"] == "orbit"})


def figure(count=60, seed=0):
    """An upright shape with clear colours."""
    g = torch.Generator().manual_seed(seed)
    means = (torch.rand(count, 3, generator=g) - 0.5) * torch.tensor([0.9, 0.5, 1.6])
    colours = torch.rand(count, 3, generator=g)
    return {"means": means, "scales": torch.full((count, 3), math.log(0.09)), "quats": torch.tensor([[1.0, 0, 0, 0]]).repeat(count, 1),
            "opacities": torch.full((count,), 2.5), "sh0": ((colours - 0.5) / 0.28209479)[:, None], "shN": torch.zeros(count, 0, 3)}


def film(splat, places, size=40, focal=48.0):
    viewmats = torch.tensor(np.stack([camera(*p) for p in places]), dtype=torch.float32)
    K = torch.tensor([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])
    drawn = [splats.render(splat, v, K, size, torch.zeros(3))[:2] for v in viewmats]
    return {"color": torch.stack([d[0] for d in drawn]), "alpha": torch.stack([d[1] for d in drawn]), "viewmats": viewmats,
            "K": K, "Ks": K.repeat(len(places), 1, 1), "size": size, "fov": 2 * math.atan(size / 2 / focal)}


def test_corrections_keep_clips_that_disagree_from_blurring_the_splat():
    truth = figure()
    around = [(30 * k, 0) for k in range(12)]
    above = [(30 * k + 15, 35) for k in range(12)]
    # In the second clip the person is warmer, and bent: the top is 12 cm further to the side, the bottom is not.
    other = {**truth, "means": truth["means"] + torch.stack([0.12 * (truth["means"][:, 2] + 0.8) / 1.6, *torch.zeros(2, len(truth["means"]))], 1),
             "sh0": truth["sh0"] * torch.tensor([1.0, 0.9, 0.7])}
    one, two = film(truth, around), film(other, above)
    views = {k: torch.cat([one[k], two[k]]) if k in ("color", "alpha", "viewmats", "Ks") else one[k] for k in one}
    clips = ["orbit"] * 12 + ["rise_000"] * 12
    scores = {}
    for parts in ((), fit_clips.PARTS):
        splat, corrections = fit_clips.fit(views, clips, 500, 150, parts, 0, log_every=1000, spacing=0.4, faster=5)
        scores[bool(parts)] = fit_clips.predict(splat, {}, film(truth, [(30 * k, 35) for k in range(12)]), ["orbit"] * 12, range(12))["orbit"]
    assert scores[True] > scores[False] + 1.0
    top, bottom = (corrections["rise_000"].place(torch.tensor([[0.0, 0, z]]), torch.tensor([[1.0, 0, 0, 0]]))[0][0, 0].item() for z in (0.6, -0.6))
    assert top == pytest.approx(0.105, abs=0.03) and bottom == pytest.approx(0.015, abs=0.03)
    assert "| rise_000 |" in fit_clips.report(clips, {"orbit": 20.0}, corrections, splat["means"])


def test_a_splat_is_aligned_with_pictures():
    truth = {**figure(80), "shN": torch.zeros(80, 3, 3)}
    views = film(truth, [(0, 0), (90, 0), (180, 0), (270, 0)], size=64, focal=77.0)
    wrong = align_splat.apply(truth, np.array([0.03, -0.05, 0.06, 0.05, -0.04, 0.08, math.log(0.94)]))
    change, error = align_splat.find_change(wrong, views)
    fixed = align_splat.apply(wrong, change)
    assert (fixed["means"] - truth["means"]).norm(dim=1).max() < 0.004 and error < 0.01
    # A camera on the unchanged splat must show the same as the first camera on the changed one.
    moved = align_splat.apply(wrong, change)
    a = splats.render(moved, views["viewmats"][1], views["K"], 64, torch.zeros(3))[0]
    b = splats.render(wrong, align_splat.through(change, views["viewmats"][1]), views["K"], 64, torch.zeros(3))[0]
    assert (a - b).abs().max() < 1e-3
    # Other colours are found and undone.
    tinted = {**truth, "sh0": truth["sh0"] * 0.8 + 0.2, "shN": truth["shN"] * 0.8}
    same, gain, _ = align_splat.match_colours(tinted, views)
    assert (gain - 1.25).abs().max() < 0.02 and (same["sh0"] - truth["sh0"]).abs().max() < 0.05


def test_a_clip_is_followed_without_colmap(tmp_path):
    """The camera rises less than planned, comes a little nearer, and is found from the splat."""
    import place_clips

    truth, rows, true = figure(40), [], []
    for frame in range(0, 60, 8):
        turn, height = clip_paths.planned("rise_090", frame)
        matrix = camera(turn, 0.9 * height, 3 - 0.003 * frame)
        K = torch.tensor([[60.0, 0, 24], [0, 60, 32], [0, 0, 1]])
        colour, alpha = splats.rasterize(truth["means"], truth["quats"], truth["scales"].exp(), torch.sigmoid(truth["opacities"]),
                                         truth["sh0"][:, 0] * 0.28209479 + 0.5, torch.tensor(matrix, dtype=torch.float32), K, 48, 64, torch.zeros(3))[:2]
        straight = (colour / alpha.clamp_min(1e-3)).clamp(0, 1)
        rows.append({"clip": "rise_090", "frame": frame, "turn": turn, "height": height,
                     "picture": (straight.numpy()[..., ::-1] * 255).round().astype(np.uint8), "mask": (alpha[..., 0].numpy() * 255).round().astype(np.uint8)})
        true.append(matrix)
    found = place_clips.follow(truth, rows, "rise_090", true[0], 60.0, height=64)
    assert len(found) == len(rows)
    for i, (matrix, _) in found.items():
        assert clip_paths.apart(find_cameras.seen_from(matrix), find_cameras.seen_from(true[i])) < 1.0
        assert np.linalg.norm(matrix[:3, 3] - true[i][:3, 3]) < 0.03


def test_fitting_from_the_command_line(tmp_path):
    truth, frames = figure(30), []
    places = [(clip, *clip_paths.planned(clip, f), f) for clip in ("orbit", "rise_000") for f in range(0, 120, 20)]
    drawn = film(truth, [(t, h) for _, t, h, _ in places], size=24, focal=29.0)
    for i, (clip, _, _, frame) in enumerate(places):
        alpha = drawn["alpha"][i]
        rgba = torch.cat([(drawn["color"][i] / alpha.clamp_min(1e-3)).clamp(0, 1), alpha.clamp(0, 1)], -1)
        Image.fromarray((rgba * 255).round().byte().numpy(), "RGBA").save(tmp_path / f"{i}.png")
        frames.append({"file_path": f"{i}.png", "clip": clip, "frame": frame, "transform_matrix":
                       (np.linalg.inv(drawn["viewmats"][i].double().numpy()) @ np.diag([1.0, -1, -1, 1])).tolist()})
    (tmp_path / "transforms_clips.json").write_text(json.dumps({"camera_angle_x": drawn["fov"], "w": 24, "h": 24, "frames": frames}))
    fit_clips.main([str(tmp_path), str(tmp_path / "all.ply"), "--steps", "40", "--points", "60", "--keep", "4"])
    assert "| rise_000 |" in (tmp_path / "all.md").read_text() and len(splats.load_ply(tmp_path / "all.ply")["means"]) > 0
    fit_clips.main([str(tmp_path), str(tmp_path / "orbit.ply"), "--steps", "40", "--points", "60", "--only", "orbit", "--correct"])
    fit_clips.main([str(tmp_path), str(tmp_path / "steady.ply"), "--steps", "40", "--points", "60", "--orbit-share", "0.5",
                    "--from-height", "30", "--steady", "1e-3"])
    assert "| rise_000 |" in (tmp_path / "steady.md").read_text()
    assert "rise_000" not in (tmp_path / "orbit.md").read_text()


def test_the_four_sides_are_found_in_a_video():
    import turned_pictures

    ways = torch.zeros(20, 5)
    ways[:, 0] = -torch.arange(20) * 19.0  # turns the other way around
    found = turned_pictures.nearest(ways)
    assert [i for i, _ in found] == [0, 14, 9, 5] and max(off for _, off in found) <= 9.5
    # Cut off at the lower edge of a picture of 1000 lines: the cut ends there too.
    width, height, top = turned_pictures.window([(400, 200, 700, 1000)] * 4, [500, 550, 560, 600], 1000, at_edge=True)
    assert abs(width / height - 0.75) < 0.01 and abs(top + height - 1000) <= 1 and width >= 400
    _, height, top = turned_pictures.window([(400, 200, 700, 1000)] * 4, [550] * 4, 1000)
    assert abs(top + height / 2 - 600) <= 1 and top + height > 1000  # stands free


def test_the_views_for_scoring_are_not_the_given_ones():
    text = (ROOT / "data/rocketbox/clips.py").read_text()
    names = {"__builtins__": {"range": range}}
    exec(text[text.index("CHECK = {"):text.index("FILL =")], names)
    for name, places in names["CHECK"].items():
        assert min(clip_paths.apart(place, (turn, 0)) for place in places for turn in clip_paths.STARTS) > 20, name


def test_a_dark_background_does_not_shine_through():
    xs = np.arange(60, dtype=np.float32)
    share = np.clip((xs - 27) / 6, 0, 1)[None].repeat(40, 0)  # a soft edge, 6 pixels wide
    picture = (share[..., None] * [200, 120, 90] + (1 - share[..., None]) * [20, 22, 20]).round().astype(np.uint8)
    mask = (share * 255).round().astype(np.uint8)
    alone = find_cameras.without_background(picture, mask)
    seen = share > 0.15
    assert np.abs(alone[seen].astype(int) - [200, 120, 90]).max() <= 8
    assert picture[seen].astype(int).min(0)[0] < 60 and (alone[share == 1] == picture[share == 1]).all()


def test_a_clip_that_starts_from_the_wrong_picture_is_made_again(tmp_path, monkeypatch):
    def picture(path, column):
        pixels = np.full((128, 96, 3), 128, np.uint8)
        pixels[20:110, column:column + 20] = (200, 40, 40)
        Image.fromarray(pixels).save(path)
        return path

    given = [picture(tmp_path / f"{i}.png", 10 + 25 * i) for i in range(4)]
    asked = []

    def fake(comfyui, nodes, server):
        asked.append((nodes["save"]["inputs"]["filename_prefix"], nodes["noise"]["inputs"]["noise_seed"]))
        clip, seed = asked[-1][0].split("_", 1)[1], asked[-1][1]
        angle = 0 if clip == "orbit" else int(clip.split("_")[1])
        shown = 0 if clip == "rise_090" and seed == 5 else angle // 90  # the first try starts from the front
        frames = [given[shown]] * make_clips.FRAMES
        if clip == "orbit":
            for turn in (90, 180, 270):
                frames[clip_paths.frame_at(turn)] = given[turn // 90]
        return frames, 1.0

    monkeypatch.setattr(make_clips, "run", fake)
    monkeypatch.setattr(make_clips, "on_grey", lambda path, out: Path(out).write_bytes(Path(path).read_bytes()) and out)
    (tmp_path / "caption.txt").write_text(CAPTION)
    make_clips.main([str(tmp_path / "clips"), "--pictures", *map(str, given), "--subject", "man", "--prompt",
                     str(tmp_path / "caption.txt"), "--comfyui", str(tmp_path), "--seed", "5"])
    assert [seed for name, seed in asked if name.endswith("rise_090")] == [5, 6] and len(asked) == 6
    assert (tmp_path / "clips/frames.json").exists()
