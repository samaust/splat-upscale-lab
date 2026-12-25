"""Simple adjustments that need no AI model, useful as baselines and for clean-up.

--fill-gaps DATA --size N
    3DGS renderers blur every Gaussian by a fraction of a pixel. A splat fitted to small images
    relies on that blur, so close up its Gaussians are too thin and gaps open between them. This
    widens each one by the blur it had at N pixels, using the cameras of the test set DATA.
--min-opacity X
    Remove Gaussians whose opacity is below X (0 to 1).
"""
import argparse
import math

import torch
from splats import load_ply, load_views, save_ply

RENDERER_BLUR = 0.3  # variance in square pixels that gsplat and the original 3DGS add


def fill_gaps(splat, views):
    c2w = torch.linalg.inv(views["viewmats"])
    offsets = splat["means"].mean(0) - c2w[:, :3, 3]
    distance = (offsets * c2w[:, :3, 2]).sum(1).mean()
    pixel = distance / views["K"][0, 0]  # size of one pixel at the subject
    variance = (2 * splat["scales"]).exp() + RENDERER_BLUR * pixel**2
    return {**splat, "scales": 0.5 * variance.log()}


def remove_faint(splat, min_opacity):
    keep = torch.sigmoid(splat["opacities"]) >= min_opacity
    return {k: v[keep] for k, v in splat.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--fill-gaps", metavar="DATA")
    parser.add_argument("--size", type=int, help="image size the splat was fitted to")
    parser.add_argument("--min-opacity", type=float)
    args = parser.parse_args()
    if args.fill_gaps and not args.size:
        parser.error("--fill-gaps needs --size")
    splat = load_ply(args.input)
    before = len(splat["means"])
    if args.fill_gaps:
        splat = fill_gaps(splat, load_views(args.fill_gaps, "train", args.size))
    if args.min_opacity is not None:
        splat = remove_faint(splat, args.min_opacity)
    save_ply(args.output, splat)
    print(f"{args.output}: {len(splat['means']):,} of {before:,} Gaussians kept")


if __name__ == "__main__":
    main()
