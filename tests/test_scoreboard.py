import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import scoreboard  # noqa: E402


def write(root, character, run, likeness, lpips=None):
    """Scores as compare_splats.py and likeness.py leave them, with two pictures in each set."""
    folder = root / character / f"run_{run}/scores"
    folder.mkdir(parents=True)
    lpips = lpips or {m: 1 - v for m, v in likeness.items()}
    (folder / "scores.json").write_text(json.dumps({
        m: {s: {"psnr": [20, 22], "ssim": [0.5, 0.5], "texture": [0.2, 0.4], "lpips": [v - 0.01, v + 0.01]} for s in ("test", "face")}
        for m, v in lpips.items()}))
    (folder / "likeness.json").write_text(json.dumps({"a different person": 0.0, **likeness}))


def winner(root, situation, measure="likeness"):
    scores, _ = scoreboard.read(root)
    return next(r for r in scoreboard.winners(scores) if (r["situation"], r["measure"]) == (situation, measure))


def test_only_a_lead_in_every_run_is_clear(tmp_path):
    write(tmp_path, "A", 1, {"low": 0.5, "anchorsplat": 0.80, "photo1": 0.90, "photo1_qwen": 0.93})
    write(tmp_path, "A", 2, {"low": 0.5, "anchorsplat": 0.82, "photo1": 0.91, "photo1_qwen": 0.94})
    write(tmp_path, "B", 1, {"low": 0.4, "anchorsplat": 0.70, "photo1": 0.80, "photo1_qwen": 0.79})
    write(tmp_path, "B", 2, {"low": 0.4, "anchorsplat": 0.72, "photo1": 0.78, "photo1_qwen": 0.82})
    row = winner(tmp_path, "The splat and 1 sharp photo")
    assert row["best"] == "photo1_qwen" and row["close"] == ["photo1"]
    assert row["score"] == pytest.approx(0.87)
    assert winner(tmp_path, "Only the splat")["best"] == "anchorsplat"
    assert winner(tmp_path, "Only the splat")["close"] == []
    assert winner(tmp_path, "The splat and 1 sharp photo", "face_lpips")["best"] == "photo1_qwen"  # lower is better


def test_one_run_is_never_clear(tmp_path):
    write(tmp_path, "A", 1, {"low": 0.1, "anchorsplat": 0.9})
    assert winner(tmp_path, "Only the splat")["close"] == ["low"]
    assert "±" not in scoreboard.report(*scoreboard.read(tmp_path)).split("## ")[0].split("± is")[0]


def test_a_method_that_failed_somewhere_is_left_out(tmp_path, capsys):
    write(tmp_path, "A", 1, {"low": 0.5, "anchorsplat": 0.9, "seedvr2": 0.99})
    write(tmp_path, "B", 1, {"low": 0.5, "anchorsplat": 0.9})
    assert winner(tmp_path, "Only the splat")["best"] == "anchorsplat"
    scoreboard.main([str(tmp_path)])
    assert "left out: Video upscaling with SeedVR2" in (tmp_path / "scoreboard.md").read_text()
    assert json.loads((tmp_path / "scoreboard.json").read_text())["scores"]["seedvr2"]["likeness"] == {"A": {"run_1": 0.99}}


def test_table_and_minutes(tmp_path):
    write(tmp_path, "A", 1, {"low": 0.5, "anchorsplat": 0.80, "photo1": 0.9, "splatsure": 0.7})
    write(tmp_path, "A", 2, {"low": 0.5, "anchorsplat": 0.84, "photo1": 0.9, "splatsure": 0.7})
    for run in (1, 2):
        folder = tmp_path / f"A/run_{run}/seconds"
        folder.mkdir()
        for name, seconds in {"low": 600, "anchorsplat": 60, "photo1": 60 * run, "splatsure": 600, "swinir": 120}.items():
            (folder / name).write_text(f"{seconds}\n")
    scores, seconds = scoreboard.read(tmp_path)
    text = scoreboard.report(scores, seconds)
    line = next(x for x in text.splitlines() if x.startswith("| splat | AnchorSplat"))
    assert "0.820 ± 0.040" in line and "21.00 ± 0.00" in line and line.endswith("| 1 |")
    assert scoreboard.minutes("photo1", seconds) == pytest.approx(2.5)  # AnchorSplat first, and the average of 1 and 2
    assert scoreboard.minutes("splatsure", seconds) == pytest.approx(12)
    assert scoreboard.minutes("srgs", seconds) is None
    seconds |= {"seedvr2": [240], "photos3_body": [30]}
    assert scoreboard.minutes("photos3_body", seconds) == pytest.approx(5.5)  # AnchorSplat, SeedVR2 and the refit


# Stands in for every program: notes the command, and writes the file that the script expects.
FAKE = """#!{python}
import json, os, sys
from pathlib import Path
arguments = sys.argv[1:]
with open({log!r}, "a") as log:
    log.write(json.dumps([Path(sys.argv[0]).name, os.environ.get("SEED"), *arguments]) + "\\n")
if os.environ.get("BREAK") and any(os.environ["BREAK"] in a for a in arguments):
    sys.exit(1)
for a in arguments:
    if a.endswith(".new.ply"):
        Path(a).write_text("splat")
name = Path(arguments[0]).name if arguments else ""
if arguments[1:] and arguments[1].endswith("film-large"):
    Path(arguments[1]).mkdir(parents=True)
if name == "compare_splats.py":
    Path(arguments[2]).mkdir(parents=True, exist_ok=True)
if name == "likeness.py":
    Path(arguments[arguments.index("--json") + 1]).write_text("{{}}")
if name == "orbit_frames.py":
    Path(arguments[2]).mkdir(parents=True)
    (Path(arguments[2]) / "transforms_frames.json").touch()
"""


@pytest.fixture
def lab(tmp_path):
    """The script in a folder where every program is a stand-in, with one character already rendered."""
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    root, log = tmp_path / "lab", tmp_path / "log"
    fake = FAKE.format(python=sys.executable, log=str(log))
    for name in ("work/tools-venv/bin/python", "methods/anchorsplat/upscale.sh", "methods/video_upscale/upscale.sh",
                 "methods/srgs/train.sh", "methods/splatsure/train.sh"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(fake)
        (root / name).chmod(0o755)
    (root / "experiments").mkdir()
    for name in ("scoreboard.sh", "real_scans.sh"):
        shutil.copy(ROOT / "experiments" / name, root / "experiments")
    for name in ("work/rocketbox-renders/Someone/transforms_closeup.json", "work/rocketbox-renders/Someone/closeup/000.png",
                 "work/scoreboard-photos/Someone/colmap/sparse/0/points3D.ply"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()
    (root / "work/scoreboard-photos/Someone/enlarged").write_text("90\n")

    def run(script="scoreboard.sh", who=("Someone",), **settings):
        log.write_text("")
        done = subprocess.run(["bash", str(root / "experiments" / script), *who], capture_output=True, text=True,
                              env={**os.environ, **settings})
        return done, [json.loads(line) for line in log.read_text().splitlines()]

    return root, run


def test_the_script_makes_everything_twice_and_only_once(lab):
    root, run = lab
    done, commands = run()
    assert done.returncode == 0, done.stderr
    made = {p.stem for p in (root / "outputs/scoreboard/Someone/run_2").glob("*.ply")}
    assert made == set(scoreboard.METHODS)
    # Both runs do the same, with their own seed in every program that has one.
    seeds = [c[c.index("--seed") + 1] if "--seed" in c else c[1] for c in commands
             if "--seed" in c or c[0] in ("train.sh",) or "film-large" in c[-2]]
    assert len(seeds) == 34 and seeds == ["1"] * 17 + ["2"] * 17
    done, again = run()
    assert done.returncode == 0 and [Path(c[2]).name for c in again] == ["scoreboard.py"]  # only the table is made again


def test_a_failure_does_not_stop_the_rest(lab):
    root, run = lab
    done, _ = run(RUNS="1", BREAK="photo1_edgar.new.ply")
    assert done.returncode == 1 and done.stderr.strip().endswith("Failed: Someone/run_1/photo1_edgar")
    made = {p.stem for p in (root / "outputs/scoreboard/Someone/run_1").glob("*.ply")}
    assert made == set(scoreboard.METHODS) - {"photo1_edgar"}
    done, commands = run(RUNS="1", PARTS="photo")
    assert done.returncode == 0 and len(commands) == 1


def test_only_some_splats(lab):
    root, run = lab
    (root / "work/scoreboard-photos/Someone/enlarged").unlink()  # needs an AI that this part does without
    wanted = {"low", "anchorsplat", "seedvr2", "photos3", "photos3_body", "seedvr2_photos3"}
    done, _ = run(RUNS="1", ONLY=" ".join(wanted), PARTS="prepare start splat photo combined score")
    assert done.returncode == 0, done.stderr
    assert {p.stem for p in (root / "outputs/scoreboard/Someone/run_1").glob("*.ply")} == wanted


def test_scans_of_real_people(lab):
    root, run = lab
    for name in ("work/blender-venv/bin/python", "data/scans/download.sh"):
        (root / name).parent.mkdir(parents=True)
        shutil.copy(root / "work/tools-venv/bin/python", root / name)
    done, commands = run("real_scans.sh", who=())
    assert done.returncode == 0, done.stderr
    people = json.loads((ROOT / "data/scans/people.json").read_text())
    assert {c[2] for c in commands if c[0] == "download.sh"} == set(people)
    renders = [c[2:] for c in commands if "render_scan.py" in c[2]]
    assert {Path(c[1]).name for c in renders} == {Path(c[2]).name for c in renders} == set(people)
    assert all(c[c.index("--size") + 1] == "2048" for c in renders)
    # Everything is twice as large as in the scoreboard, and nothing gets mixed up with it.
    sizes = {(Path(c[2]).name, c[c.index(o) + 1]) for c in commands for o in ("--size", "--resolution") if o in c}
    assert sizes == {("render_scan.py", "2048"), ("photo_set.py", "512"), ("orbit_frames.py", "512"), ("sharpen_face.py", "2048")}
    assert [c[-1] for c in commands if str(c[-2]).endswith("film-large")] == ["2048"] * len(people)
    for person in people:
        made = {p.stem for p in (root / f"outputs/real_scans-2048/{person}/run_1").glob("*.ply")}
        assert made == {"low", "anchorsplat", "seedvr2", "photos3", "photos3_body", "seedvr2_photos3"}
    assert not (root / "outputs/scoreboard").exists()


def test_the_script_gives_valid_options(lab, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("gsplat")
    monkeypatch.setenv("SPLAT_CPU", "1")
    import sharpen_face

    root, run = lab
    data = root / "work/rocketbox-renders/Someone"
    (data / "transforms_closeup.json").write_text(json.dumps({"camera_angle_x": 0.2, "w": 64, "h": 64, "frames": [{}] * 8}))
    _, commands = run(RUNS="1")
    ways, starts = {}, {}
    for command in commands:
        if command[2:] and command[2].endswith("sharpen_face.py"):
            way = sharpen_face.options([*command[3:], "--ai-python", sys.executable])
            name = Path(way.output).name.split(".")[0]
            starts[name] = (Path(way.input).name, Path(way.body).name if way.body else None)
            ways[name] = (len(way.use), way.side_views, way.model if way.side_views == "ai" else None,
                                                         Path(way.views_from).name if way.views_from else None)
    assert ways == {
        "photo1": (1, "real", None, None), "photo1_edgar": (1, "ai", "edgar", "photos"),
        "photo1_qwen": (1, "ai", "qwen", "input"), "photo1_qwen_edgar": (1, "ai", "edgar", "photo1_qwen.ply"),
        "photos3": (3, "real", None, None), "photos3_edgar": (3, "ai", "edgar", "photos"),
        "photos3_body": (3, "real", None, None), "photos3_body_finer": (3, "real", None, None), "seedvr2_photos3": (3, "real", None, None)}
    assert starts == {**dict.fromkeys(ways, ("anchorsplat.ply", None)), "photos3_body": ("anchorsplat.ply", "seedvr2.ply"),
                      "photos3_body_finer": ("anchorsplat.ply", "seedvr2_finer.ply"), "seedvr2_photos3": ("seedvr2.ply", None)}
    assert sorted(c[c.index("--finer") + 1] for c in commands if "--finer" in c) == ["3", "4"]


def test_with_seed_changes_what_a_script_fixes(tmp_path):
    pytest.importorskip("torch")
    (tmp_path / "helper.py").write_text("NAME = 'found'\n")
    (tmp_path / "script.py").write_text(
        "import random, sys\nimport numpy as np\nimport torch\nfrom random import randint\nfrom helper import NAME\n"
        "random.seed(0); np.random.seed(0); torch.manual_seed(0)\n"
        "print(NAME, sys.argv[1:], randint(0, 10**9), np.random.random(), torch.rand(()).item())\n")

    def output(*command):
        return subprocess.run([sys.executable, *command, "script.py", "--steps", "3"], cwd=tmp_path, capture_output=True,
                              text=True, check=True).stdout

    tool = str(ROOT / "tools/with_seed.py")
    plain, zero, one, again = output(), output(tool, "0"), output(tool, "1"), output(tool, "1")
    assert plain == zero and one == again
    assert plain.startswith("found ['--steps', '3']")
    assert all(a != b for a, b in zip(plain.split()[3:], one.split()[3:], strict=True))
