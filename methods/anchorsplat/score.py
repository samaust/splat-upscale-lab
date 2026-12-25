"""Show the scores of AnchorSplat's own evaluation next to the published ones.

They come from the evaluation's log. Its per-image JSON files are no use here: they only keep the
last few images of each object.
"""
import argparse
import re
from pathlib import Path

# "Verified metrics" table of the AnchorSplat README, 30-scene test set.
PUBLISHED = {
    "input": {"psnr": 31.04, "ssim": 0.917, "lpips": 0.077},
    "1x": {"psnr": 36.42, "ssim": 0.944, "lpips": 0.064},
    "20x": {"psnr": 36.51, "ssim": 0.944, "lpips": 0.055},
}
LINE = re.compile(r"(Input 3DGS: )?Test-\w+: psnr: ([\d.]+) ssim: ([\d.]+) lpips: ([\d.]+)")


def read_scores(text):
    """Latest scores in a log: {'input': {...}, 'output': {...}}."""
    scores = {}
    for is_input, *values in LINE.findall(text):
        scores["input" if is_input else "output"] = dict(zip(("psnr", "ssim", "lpips"), map(float, values)))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir")
    parser.add_argument("--variant", choices=["20x", "1x"], required=True)
    args = parser.parse_args()

    logs = sorted(Path(args.result_dir).rglob("*.log"), key=lambda p: p.stat().st_mtime)
    scores = read_scores("\n".join(p.read_text(errors="replace") for p in logs))
    if len(scores) != 2:
        raise SystemExit(f"No finished evaluation found in {args.result_dir}")
    print("| Splat | PSNR (published) | SSIM (published) | LPIPS (published) |")
    print("| --- | --- | --- | --- |")
    for name, ours in (("input", scores["input"]), (args.variant, scores["output"])):
        ref = PUBLISHED[name]
        print(
            f"| {name} | {ours['psnr']:.2f} ({ref['psnr']:.2f}) "
            f"| {ours['ssim']:.3f} ({ref['ssim']:.3f}) | {ours['lpips']:.3f} ({ref['lpips']:.3f}) |"
        )


if __name__ == "__main__":
    main()
