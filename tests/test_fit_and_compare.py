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


def test_cut_finer_looks_the_same_with_smaller_dots(capsys):
    splat = small_splat()
    splat["scales"][:] = torch.tensor([0.12, 0.02, 0.06]).log()
    splat["quats"] = torch.tensor([[math.cos(0.3), 0, math.sin(0.3), 0]] * 8)  # turned in the picture
    camera = torch.tensor(np.linalg.inv(orbit_frames.orbit(np.zeros(3), 2.5, 1, 1, 0, 0)[0] @ np.diag([1.0, -1, -1, 1])),
                          dtype=torch.float32)
    K = torch.tensor([[60.0, 0, 16], [0, 60, 16], [0, 0, 1]])
    half = torch.tensor([[30.0, 0, 8], [0, 30, 8], [0, 0, 1]])
    away = torch.tensor(np.diag([1.0, -1, -1, 1]), dtype=torch.float32) @ camera  # looks the other way
    sizes, directions = refine_splat.seen_by(splat, [(camera, K, 32), (camera, half, 16)])
    assert torch.allclose(sizes, (splat["means"][:, 1] + 2.5) / 60)  # the sharper of the two pictures counts
    assert (directions[:, 1] > 0.9).all()
    assert refine_splat.seen_by(splat, [(away, K, 32)])[0].isinf().all()
    limits = torch.full((8,), 0.05)
    limits[0] = torch.inf  # not seen: stays whole and needs no lining
    finer = refine_splat.cut_finer(splat, limits, directions)
    widths = finer["scales"].exp().max(dim=1).values
    assert (widths > 0.05).sum() == 1 + 7 and len(widths) > 7 * 4
    assert torch.equal(finer["means"][0], splat["means"][0])
    assert torch.allclose(finer["means"][-7:], splat["means"][1:] + 0.12 * directions[1:])
    # A side that points away from the viewer gets shorter, without more pieces, and faint dots stay as they are.
    deep = {**splat, "scales": torch.tensor([[0.02, 0.12, 0.02]] * 8).log(), "quats": torch.tensor([[1.0, 0, 0, 0]] * 8),
            "opacities": torch.tensor([-4.0] + [4.0] * 7)}
    shorter = refine_splat.cut_finer(deep, torch.full((8,), 0.05), torch.tensor([[0.0, 1, 0]] * 8))
    assert len(shorter["means"]) == 8 + 7 and (shorter["scales"].exp().max(dim=1).values > 0.05).sum() == 1 + 7
    with torch.no_grad():
        images = [splats.render(s, camera, K, 32, torch.ones(3))[0] for s in (splat, finer)]
        nothing = (images[0] - 1).abs().mean()
    assert (images[0] - images[1]).abs().mean() < 0.45 * nothing
    assert len(refine_splat.cut_finer(splat, limits, directions, most=40)["means"]) <= 40
    assert "Stopped" in capsys.readouterr().out


def test_texture_counts_fine_detail_in_the_right_place():
    x = torch.arange(64.0)
    fine = (0.5 + 0.2 * torch.sin(1.5 * x)[:, None] * torch.sin(1.5 * x)).expand(3, 64, 64).permute(1, 2, 0)
    inside = torch.zeros(64, 64, 1, dtype=torch.bool)
    inside[10:-10, 10:-10] = True
    score = lambda image: compare_splats.texture(image, fine, inside)  # noqa: E731
    smooth = torch.full_like(fine, 0.5)
    smooth[:32] = 0.4
    assert score(fine) == pytest.approx(1, abs=1e-3)
    assert score(0.5 * fine) == pytest.approx(1, abs=1e-3)  # the same detail in a darker picture
    assert abs(score(smooth)) < 0.1 and abs(score(fine.roll(1, 0))) < 0.2 and score(1 - fine) < -0.9
    outside = torch.where(inside, fine, torch.rand(64, 64, 3, generator=torch.Generator().manual_seed(0)))
    assert score(outside) > 0.95


def test_only_a_finer_splat_can_show_fine_texture(tmp_path):
    """One wide flat dot per hand's breadth cannot turn into a fine pattern, however long it is refitted."""
    grid = torch.linspace(-0.3, 0.3, 7)
    x, z = (t.flatten() for t in torch.meshgrid(grid, grid, indexing="ij"))
    signs = 1 - 2 * ((torch.arange(49) % 2).float())
    truth = {"means": torch.stack([x, 0 * x, z], 1), "scales": torch.full((49, 3), math.log(0.04)),
             "quats": torch.tensor([[1.0, 0, 0, 0]] * 49), "opacities": torch.full((49,), 4.0),
             "sh0": 0.3 * signs[:, None, None].repeat(1, 1, 3), "shN": torch.zeros(49, 15, 3)}
    coarse = torch.linspace(-0.2, 0.2, 2)
    x, z = (t.flatten() for t in torch.meshgrid(coarse, coarse, indexing="ij"))
    start = {"means": torch.stack([x, 0 * x, z], 1), "scales": torch.tensor([[0.2, 0.02, 0.2]] * 4).log(),
             **{k: truth[k][:4] for k in ("quats", "opacities", "shN")}, "sh0": torch.zeros(4, 1, 3)}
    front = [side_views.turned(orbit_frames.orbit(np.zeros(3), 2.5, 1, 1, 0, 0)[0], a, 0, 2.5) for a in (-15, 0)]
    orbit_frames.film(truth, tmp_path, front, math.radians(16), 24)
    (tmp_path / "transforms_closeup.json").write_text((tmp_path / "transforms_frames.json").read_text())
    photos = refine_splat.load_photos(tmp_path / "closeup")
    views = [(v, K, 24) for v, K in zip(photos["viewmats"], photos["Ks"])]

    def error(splat):
        with torch.no_grad():
            image = splats.render(splat, photos["viewmats"][1], photos["K"], 24, torch.ones(3))[0]
        return (image - (photos["color"][1] + 1 - photos["alpha"][1])).abs().mean().item()

    sizes, directions = refine_splat.seen_by(start, views)
    finer = refine_splat.cut_finer(start, sizes, directions)
    results = [error(refine_splat.refine(s, [refine_splat.load_pair(tmp_path, size=24)], steps=200, photos=photos, photo_share=1))
               for s in (start, finer)]
    assert results[1] < 0.6 * results[0], results


def test_lay_surface_puts_the_photos_on_the_fog():
    """A ball of large faint dots, and three photos that show a pattern far finer than those."""
    chance = torch.Generator().manual_seed(1)
    away = torch.nn.functional.normalize(torch.randn(600, 3, generator=chance), dim=1)
    fog = {"means": away * (0.15 + 0.004 * torch.randn(600, 1, generator=chance)), "scales": torch.full((600, 3), math.log(0.025)),
           "quats": torch.tensor([[1.0, 0, 0, 0]] * 600), "opacities": torch.full((600,), -0.5), "sh0": torch.zeros(600, 1, 3),
           "shN": torch.zeros(600, 15, 3)}
    front, size = orbit_frames.orbit(np.zeros(3), 1.7, 1, 1, 0, 0)[0], 64
    K = torch.tensor([[size / 2 / math.tan(math.radians(6)), 0, size / 2], [0, size / 2 / math.tan(math.radians(6)), size / 2], [0, 0, 1]])
    viewmats = torch.stack([torch.tensor(np.linalg.inv(side_views.turned(front, a, 0, 1.7) @ np.diag([1.0, -1, -1, 1])),
                                         dtype=torch.float32) for a in (0, 45, -45)])
    with torch.no_grad():
        solid = torch.stack([(splats.render(fog, v, K, size, torch.zeros(3))[1] > 0.5).float() for v in viewmats])
    stripes = (0.5 + 0.4 * torch.sign(torch.sin(torch.arange(size) * 1.2)))[:, None, None].repeat(1, size, 3)
    photos = {"viewmats": viewmats, "Ks": K[None].repeat(3, 1, 1), "size": size, "alpha": solid, "color": stripes * solid}
    result = refine_splat.lay_surface(fog, photos, 1, (0.0, 0.0, 0.0), 0.3)
    layer = {k: v[600:] for k, v in result.items()}
    assert 1500 < len(layer["means"]) < 3 * solid[0].sum()  # what several photos see is covered once
    assert ((layer["means"].norm(dim=1) - 0.15).abs() < 0.03).float().mean() > 0.95
    outward = 1 - 2 * (layer["quats"][:, 1] ** 2 + layer["quats"][:, 2] ** 2)  # the z part of the third axis
    assert (outward - torch.nn.functional.normalize(layer["means"], dim=1)[:, 2]).abs().mean() < 0.2
    with torch.no_grad():
        errors = [[(splats.render(s, v, K, size, torch.ones(3))[0] - c - 1 + a).abs().mean()
                   for v, c, a in zip(viewmats, photos["color"], solid)] for s in (fog, result)]
    assert sum(errors[1]) < 0.7 * sum(errors[0])
    untouched = refine_splat.lay_surface(fog, photos, 1, (5.0, 0.0, 0.0), 0.3)  # the head is somewhere else
    assert all(torch.equal(untouched[k], fog[k]) for k in fog)


def ball_maps(count, error, pattern):
    """What `count` cameras around a ball of 15 cm see: its colours, and its depth, wrong by a wave of `error`."""
    front, n = orbit_frames.orbit(np.zeros(3), 1.7, 1, 1, 0, 0)[0], 200
    focal = n / 2 / math.tan(math.radians(6))
    K, maps = torch.tensor([[focal, 0, n / 2], [0, focal, n / 2], [0, 0, 1]]), []
    for turn in (0, 40, -40)[:count]:
        viewmat = torch.tensor(np.linalg.inv(side_views.turned(front, turn, 0, 1.7) @ np.diag([1.0, -1, -1, 1])), dtype=torch.float32)
        at = (torch.arange(n) + 0.5 - n / 2) / focal
        ray = torch.stack([at[None].repeat(n, 1), at[:, None].repeat(1, n), torch.ones(n, n)], dim=-1)
        middle = viewmat[:3, 3]
        size, along = (ray**2).sum(-1), ray @ middle
        inside = along**2 - size * (middle @ middle - 0.15**2)
        z = (along - inside.clamp(min=0).sqrt()) / size
        points = (ray * z[..., None] - viewmat[:3, 3]) @ viewmat[:3, :3]
        gray = 0.5 + 0.1 * torch.sin(points @ pattern).sum(-1)
        wrong = z + error * torch.sin(points @ torch.tensor([40.0, 30, 50]))
        maps.append({"z": wrong, "true": z, "solid": inside > 0, "gray": gray, "viewmat": viewmat, "K": K, "step": 1})
    return maps


def height_error(maps):
    """Mean distance of the good parts of the surface from the ball."""
    return torch.cat([(m["points"][m["good"]].norm(dim=1) - 0.15).abs() for m in maps]).mean().item()


def test_photos_find_the_true_depth():
    chance = torch.Generator().manual_seed(0)
    pores = torch.randn(3, 40, generator=chance) * 700  # waves of about a centimetre, in all directions
    center = torch.zeros(3)
    maps = ball_maps(3, 0.004, pores)
    before = height_error([refine_splat.surface(m, center, 0.3) for m in maps])
    after = height_error(refine_splat.meet(maps, center, 0.3))
    assert before > 0.0015 and after < 0.4 * before
    # Rings look the same at every depth for cameras at one height, and a single photo tells no depth: no move.
    rings = torch.tensor([[0.0], [0.0], [900.0]])
    for maps in (ball_maps(3, 0.004, rings), ball_maps(1, 0.004, pores)):
        assert height_error(refine_splat.meet(maps, center, 0.3)) < 1.1 * before


def test_points_that_another_photo_sees_past():
    there = refine_splat.surface(ball_maps(1, 0.0, torch.ones(3, 1))[0], torch.zeros(3), 0.3)
    there["empty"] = ~there["solid"]
    towards = there["eye"] / there["eye"].norm()
    side = torch.linalg.cross(towards, torch.tensor([0.0, 0, 1]))
    points = torch.stack([0.15 * towards, 0.18 * towards, 0.1 * towards, 0.17 * side, 5 * side])
    # On the ball, floating in front of it, inside it, beside it, and out of the picture.
    assert refine_splat.in_the_way(there, points).tolist() == [False, True, False, True, False]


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
