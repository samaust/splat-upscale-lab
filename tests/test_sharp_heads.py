"""Checks that enlarged heads land exactly where the video shows them."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ["SPLAT_CPU"] = "1"
torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
pytest.importorskip("gsplat")
pytest.importorskip("imageio_ffmpeg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sharp_heads  # noqa: E402
import turning  # noqa: E402

FACTOR = 4


def scene(size, shift=0.0):
    """A striped head on a body, at any size: picture and outline. Smooth enough to be the same picture when reduced."""
    grid = (np.arange(size * 4) + 0.5) / (size * 4)
    x, y = np.meshgrid(grid, grid)
    x = x - shift
    stripes = 0.5 + 0.4 * np.sin(2 * np.pi * 30 * x) * np.cos(2 * np.pi * 26 * y)
    picture = np.stack([stripes, 0.3 + 0.5 * x, 0.2 + 0.6 * y], -1)
    head = ((x - 0.5) / 0.09) ** 2 + ((y - 0.25) / 0.12) ** 2 < 1
    body = (abs(x - 0.5) < 0.2) & (y > 0.35)
    mask = (head | body).astype(float)
    small = [cv2.resize(p, (size, size), interpolation=cv2.INTER_AREA) for p in (picture, mask)]
    return [(p * 255).round().clip(0, 255).astype(np.uint8) for p in small]


def test_squares_follow_the_head_calmly_and_stay_inside():
    boxes = [[100 + 3 * i, 5, 200 + 3 * i, 95] for i in range(40)]
    found = np.array(sharp_heads.squares(boxes, [260, 200]))
    assert len({(r - x, b - y) for x, y, r, b in found}) == 1 and (found[:, 2] - found[:, 0] == found[:, 3] - found[:, 1]).all()
    assert found.min() >= 0 and found[:, 2].max() <= 260
    assert abs(found[10, 0] + found[10, 2] - 2 * 180) <= 4


def test_an_enlarged_picture_keeps_its_detail_but_not_wrong_colours():
    truth, _ = scene(400)
    small = cv2.resize(truth, (100, 100), interpolation=cv2.INTER_AREA)
    wrong = (truth.astype(float) * 0.8 + 30).clip(0, 255).astype(np.uint8)
    fixed = sharp_heads.like_the_video(wrong, small)
    assert np.abs(fixed.astype(float) - truth).mean() < 0.35 * np.abs(wrong.astype(float) - truth).mean()
    blurry = cv2.resize(small, (400, 400), interpolation=cv2.INTER_CUBIC)
    assert np.abs(fixed.astype(float) - truth).mean() < 0.7 * np.abs(blurry.astype(float) - truth).mean()


def test_enlarged_heads_land_where_the_video_shows_them(tmp_path):
    size, count = 200, 12
    person = turning.Person([0, 0, 1.2], [0, 0, 1.55], 0.02)
    # A head at the height of a quarter of the picture, which moves to the right by one pixel per frame.
    camera = {"rotation": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], "shift": [0, 1.0, 3], "focal": 200.0, "size": [size, size]}
    head = [0.0, 0.0, 1.75, 0.3]
    camera["shift"][1] = head[2] - 3 * 0.25  # so that it is drawn 50 pixels above the middle
    frames, video, large = tmp_path / "turn", tmp_path / "in.avi", []
    (frames / "frames").mkdir(parents=True)
    (frames / "masks").mkdir()
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 25, (size, size))
    rows = []
    for i in range(count):
        picture, mask = scene(size, i / size)
        large.append(scene(size * FACTOR, i / size))
        writer.write(picture[..., ::-1])
        if i in (0, 4, 11):
            cv2.imwrite(str(frames / f"frames/{i:04d}.png"), picture[..., ::-1])
            cv2.imwrite(str(frames / f"masks/{i:04d}.png"), mask)
            rows.append({"file": f"frames/{i:04d}.png", "frame": i, "seconds": i / 25, "kept": i == 11})
    writer.release()
    (frames / "frames.json").write_text(json.dumps({"size": [size, size], "frames": rows}))
    used = turning.Frames(frames, kept=False)
    ways = torch.tensor([[0.0, 0, i * 3 / 200, 0, 0] for i in (0, 4)])
    poses = torch.zeros(2, 12)
    turning.save_motion(tmp_path / "motion.json", camera, person, [0, 0, size, size], head, used, ways, poses)

    heads = tmp_path / "heads"
    sharp_heads.main(["cut", str(video), str(tmp_path / "motion.json"), str(frames), str(heads)])
    info = json.loads((heads / "heads.json").read_text())
    assert [r["frame"] for r in info] == [0, 2, 4, 6]  # nothing within 3 frames of the kept one
    # A perfect upscaler, except that it makes everything darker.
    (heads / "upscaled").mkdir()
    for i, row in enumerate(info):
        left, top, right, bottom = (FACTOR * v for v in row["box"])
        picture = large[row["frame"]][0][top:bottom, left:right, ::-1]
        cv2.imwrite(str(heads / f"upscaled/{i:05d}.png"), (picture * 0.9).astype(np.uint8))
    sharp_heads.main(["finish", str(heads), str(heads / "upscaled")])
    (heads / "masks").mkdir()
    for row in info:
        left, top, right, bottom = (FACTOR * v for v in row["box"])
        cv2.imwrite(str(heads / f"masks/{row['frame']:04d}.png"), large[row["frame"]][1][top:bottom, left:right])

    sharp = sharp_heads.SharpHeads(heads)
    assert sharp.factor == FACTOR
    views = turning.head_views(camera, person, head, ways, poses, [size, size], 400, sharp.factor)
    assert views[1].height == 160  # 40 pixels in the video
    for i, number in enumerate((0, 4)):
        found = sharp.cut(views[i], number, used.read(i))
        big = SimpleNamespace(box=[FACTOR * v for v in views[i].box], scale=views[i].scale / FACTOR, width=views[i].width, height=views[i].height)
        wanted = turning.View.cut(big, np.dstack(large[number]))
        plain = views[i].cut(used.read(i))
        assert np.abs(found - wanted).mean() < 0.35 * np.abs(plain - wanted).mean()
        shifted = np.roll(wanted, 1, 1)  # one of its pixels, a quarter of a pixel of the video
        assert np.abs(found - wanted).mean() < 0.5 * np.abs(found - shifted).mean()
    # The same without AI.
    sharp_heads.main(["finish", str(heads), "--plain", "--size", str(4 * (info[0]["box"][2] - info[0]["box"][0])), "--output", str(heads / "plain")])
    assert len(json.loads((heads / "plain/frames.json").read_text())["frames"]) == 2
