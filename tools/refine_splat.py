"""Refit a splat to upscaled pictures of itself.

    python tools/refine_splat.py low.ply better.ply body_orbit=body_upscaled head_orbit=head_upscaled

Each pair is a folder made by orbit_frames.py and a folder with the same frames, enlarged. Two aims
are balanced: look like the enlarged frames, and, once reduced again, still match the original
ones. The second keeps the colours, outline and overall shape from drifting.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from fit_splat import Trainer, image_loss, scene_scale, shuffled
from PIL import Image
from splats import DEVICE, load_ply, load_views, save_ply


def load_pair(orbit, enlarged):
    """The original frames, plus the enlarged ones as bytes to save memory."""
    views = load_views(orbit, "frames")
    paths = sorted(Path(enlarged).glob("*.png"))
    if len(paths) != len(views["color"]):
        raise ValueError(f"{len(paths)} enlarged frames in {enlarged}, expected {len(views['color'])}")
    high = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()) for p in paths])
    size = high.shape[1]
    if high.shape[2] != size or size % views["size"]:
        raise ValueError(f"{enlarged} has {high.shape[2]}x{size} frames; expected a multiple of {views['size']}")
    K = views["K"] * (size / views["size"])
    K[2, 2] = 1
    return {**views, "high": high.to(DEVICE), "high_size": size, "high_K": K}


def reduce(image, factor):
    size = image.shape[0] // factor
    return image.reshape(size, factor, size, factor, -1).mean(dim=(1, 3))


def refine(splat, pairs, steps, original_weight=1.0, perceptual=None, perceptual_weight=0.0, crop=256, log_every=1000):
    torch.manual_seed(0)
    white = torch.ones(3, device=DEVICE)
    trainer = Trainer(splat, steps, scene_scale(pairs[0]["viewmats"]))
    index = [(p, i) for p in pairs for i in range(len(p["high"]))]
    for choice in shuffled(len(index), steps):
        views, i = index[choice]
        size = views["high_size"]
        image, alpha = trainer.draw(views["viewmats"][i], views["high_K"], size, white)
        target = views["high"][i].float() / 255
        loss = image_loss(image, target)
        if perceptual:
            y, x = torch.randint(0, size - crop + 1, (2,)).tolist()
            loss = loss + perceptual_weight * perceptual(image[y:y + crop, x:x + crop], target[y:y + crop, x:x + crop])
        both = torch.cat([image - (1 - alpha) * white, alpha], dim=-1)
        original = torch.cat([views["color"][i], views["alpha"][i]], dim=-1)
        loss = loss + original_weight * (reduce(both, size // views["size"]) - original).abs().mean()
        trainer.update(loss, log_every)
    return trainer.splat


def keep_changes_near(before, after, center, radius):
    """The refitted splat inside a sphere and the original one outside it."""
    center = torch.tensor(center, device=DEVICE)
    inside = {k: (s["means"] - center).norm(dim=1) <= radius for k, s in (("before", before), ("after", after))}
    return {k: torch.cat([before[k][~inside["before"]], after[k][inside["after"]]]) for k in before}


def perceptual_loss():
    import lpips

    model = lpips.LPIPS(net="vgg", verbose=False).to(DEVICE).eval().requires_grad_(False)
    return lambda a, b: model(*(t.permute(2, 0, 1)[None] * 2 - 1 for t in (a, b))).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("pairs", nargs="+", metavar="ORBIT=ENLARGED")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--original-weight", type=float, default=1.0)
    parser.add_argument("--perceptual-weight", type=float, default=0.1,
                        help="keeps detail that differs slightly between frames from averaging into blur; 0 turns it off")
    parser.add_argument("--only-near", type=float, nargs=4, metavar=("X", "Y", "Z", "RADIUS"),
                        help="keep the input splat unchanged outside this sphere, for close-ups")
    args = parser.parse_args()
    pairs = []
    for item in args.pairs:
        orbit, _, enlarged = item.partition("=")
        if not enlarged:
            parser.error(f"expected ORBIT=ENLARGED, got {item}")
        pairs.append(load_pair(orbit, enlarged))
    perceptual = perceptual_loss() if args.perceptual_weight else None
    before = load_ply(args.input)
    splat = refine(before, pairs, args.steps, args.original_weight, perceptual, args.perceptual_weight)
    if args.only_near:
        splat = keep_changes_near(before, splat, args.only_near[:3], args.only_near[3])
    save_ply(args.output, splat)


if __name__ == "__main__":
    main()
