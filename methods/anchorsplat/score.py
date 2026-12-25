"""Average AnchorSplat's per-image scores and compare them with the published ones."""
import argparse
import json
from pathlib import Path

# "Verified metrics" table of the AnchorSplat README, 30-scene test set.
PUBLISHED = {
    "input": {"psnr": 31.04, "ssim": 0.917, "lpips": 0.077},
    "1x": {"psnr": 36.42, "ssim": 0.944, "lpips": 0.064},
    "20x": {"psnr": 36.51, "ssim": 0.944, "lpips": 0.055},
}


def average(path):
    """Mean over every image of every scene, as AnchorSplat's own evaluation does."""
    scenes = json.loads(Path(path).read_text())
    values = {}
    for scores in scenes.values():
        for metric, per_image in scores.items():
            values.setdefault(metric, []).extend(per_image)
    return {metric: sum(v) / len(v) for metric, v in values.items()}


def find_one(root, name):
    matches = sorted(Path(root).rglob(name))
    if len(matches) != 1:
        raise SystemExit(f"Expected one {name} under {root}, found {len(matches)}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir")
    parser.add_argument("--variant", choices=["20x", "1x"], required=True)
    args = parser.parse_args()

    rows = [
        ("input", average(find_one(args.result_dir, "metrics_input.rank0.json"))),
        (args.variant, average(find_one(args.result_dir, "metrics.rank0.json"))),
    ]
    print("| Splat | PSNR (published) | SSIM (published) | LPIPS (published) |")
    print("| --- | --- | --- | --- |")
    for name, ours in rows:
        ref = PUBLISHED[name]
        print(
            f"| {name} | {ours['psnr']:.2f} ({ref['psnr']:.2f}) "
            f"| {ours['ssim']:.3f} ({ref['ssim']:.3f}) | {ours['lpips']:.3f} ({ref['lpips']:.3f}) |"
        )


if __name__ == "__main__":
    main()
