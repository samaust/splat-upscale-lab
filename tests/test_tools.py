import json
import sys
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "methods/anchorsplat")]

import score  # noqa: E402
import splat_stats  # noqa: E402


def write_splat(path, count, sh_rest=0, drop=()):
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
    names += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    names += [f"f_rest_{i}" for i in range(sh_rest)]
    names = [n for n in names if n not in drop]
    data = np.zeros(count, dtype=[(n, "f4") for n in names])
    data["x"] = np.linspace(0, 2, count)
    if "scale_0" in names:
        for i in range(3):
            data[f"scale_{i}"] = np.log(0.01)
    data["opacity"][0] = -10  # one invisible Gaussian
    PlyData([PlyElement.describe(data, "vertex")]).write(str(path))


def test_stats(tmp_path):
    write_splat(tmp_path / "a.ply", 10, sh_rest=45)
    result = splat_stats.stats(tmp_path / "a.ply")
    assert result["gaussians"] == 10
    assert result["SH degree"] == 3
    assert result["largest extent"] == pytest.approx(2)
    assert result["median size"] == pytest.approx(0.01)
    assert result["nearly invisible (%)"] == pytest.approx(10)


def test_stats_without_view_dependent_colour(tmp_path):
    write_splat(tmp_path / "a.ply", 3)
    assert splat_stats.stats(tmp_path / "a.ply")["SH degree"] == 0


def test_stats_rejects_a_plain_point_cloud(tmp_path):
    write_splat(tmp_path / "a.ply", 3, drop=("scale_0", "scale_1", "scale_2"))
    with pytest.raises(ValueError, match="scale_0"):
        splat_stats.stats(tmp_path / "a.ply")


def test_score_averages_over_images_not_scenes(tmp_path):
    path = tmp_path / "metrics.rank0.json"
    path.write_text(json.dumps({"0": {"psnr": [30.0]}, "1": {"psnr": [36.0, 36.0]}}))
    assert score.average(path) == {"psnr": 34.0}
