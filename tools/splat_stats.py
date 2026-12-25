"""Describe one or more 3DGS .ply files side by side, to compare a splat before and after upscaling."""
import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData

REQUIRED = ["x", "y", "z", "opacity", "f_dc_0", "scale_0", "scale_1", "scale_2", "rot_0"]


def stats(path):
    vertex = PlyData.read(str(path))["vertex"]
    names = {p.name for p in vertex.properties}
    missing = [n for n in REQUIRED if n not in names]
    if missing:
        raise ValueError(f"{path} is not a 3DGS splat: missing {', '.join(missing)}")
    xyz = np.stack([vertex[a] for a in "xyz"], axis=1).astype(np.float64)
    scales = np.exp(np.stack([vertex[f"scale_{i}"] for i in range(3)], axis=1).astype(np.float64))
    opacity = 1 / (1 + np.exp(-vertex["opacity"].astype(np.float64)))
    rest = sum(n.startswith("f_rest_") for n in names)
    return {
        "gaussians": len(xyz),
        "file size (MB)": Path(path).stat().st_size / 1e6,
        "SH degree": int(round((rest / 3 + 1) ** 0.5)) - 1,
        "largest extent": float((xyz.max(0) - xyz.min(0)).max()),
        # Per-Gaussian mean of the three axes, then the median: smaller means finer detail is possible.
        "median size": float(np.median(scales.mean(1))),
        "nearly invisible (%)": float((opacity < 0.05).mean() * 100),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", nargs="+")
    args = parser.parse_args()
    columns = [stats(p) for p in args.ply]
    print("| | " + " | ".join(Path(p).name for p in args.ply) + " |")
    print("| --- |" + " ---: |" * len(columns))
    for key in columns[0]:
        cells = [f"{c[key]:,}" if isinstance(c[key], int) else f"{c[key]:.4g}" for c in columns]
        print(f"| {key} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
