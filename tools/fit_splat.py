"""Fit a standard 3DGS splat to the `train` views of a rendered test set.

The images can be reduced first (--size 256) to make the kind of low-resolution splat that needs
upscaling. The splat starts from random points inside the visible outline, so nothing from the
original 3D model leaks in beyond the images themselves.

With --draw-size, the splat is drawn larger than the images and reduced to compare the two. Many small images from
different places together hold more detail than each one alone, and this brings it out without any AI.

With --enlarged, the splat has to look like larger versions of the images, on white and in the same order. Once
reduced again it also has to match the images themselves, so colours, outline and transparency stay true.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from splats import DEVICE, load_views, render, save_ply, ssim


def starting_points(views, count, seed=0, agree=1.0, close_ups=False):
    """Random points that fall inside the subject's outline in every view, or in this share of them.

    Where some views do not show everything, a point must be inside the outline of those that show it, at least half.
    With `close_ups`, a view where the subject runs out of the picture says nothing about points outside the picture.
    """
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    c2w = torch.linalg.inv(views["viewmats"])
    origins, axes = c2w[:, :3, 3], c2w[:, :3, 2]
    # Point closest to all the cameras' viewing axes, then a cube as wide as one camera sees there.
    project = torch.eye(3, device=DEVICE)[None] - axes[:, :, None] * axes[:, None, :]
    center = torch.linalg.solve(project.sum(0), (project @ origins[:, :, None]).sum(0))[:, 0]
    reach = (origins - center).norm(dim=1).max() * torch.tan(torch.tensor(views["fov"] / 2))
    edge = torch.cat([views["alpha"][:, [0, -1]].flatten(1), views["alpha"][:, :, [0, -1]].flatten(1)], 1)
    cut_off = (edge > 0.5).any(1) & close_ups
    kept, total = [], 0
    for _ in range(200):
        points = center + (torch.rand(200_000, 3, device=DEVICE, generator=generator) * 2 - 1) * reach
        seen, missed = torch.zeros(len(points), device=DEVICE), torch.zeros(len(points), device=DEVICE)
        allowed = (1 - agree) * len(views["viewmats"])
        for i, (viewmat, alpha) in enumerate(zip(views["viewmats"], views["alpha"])):
            cam = points @ viewmat[:3, :3].T + viewmat[:3, 3]
            uv = (cam @ views["Ks"][i].T)[:, :2] / cam[:, 2:]
            xy = uv.floor().long()
            inside = ((xy >= 0) & (xy < views["size"])).all(dim=1) & (cam[:, 2] > 0)
            xy = xy.clamp(0, views["size"] - 1)
            good = inside & (alpha[xy[:, 1], xy[:, 0], 0] > 0.5)
            if "known" in views:
                shown = inside & views["known"][i][xy[:, 1], xy[:, 0], 0]
                seen, good = seen + shown, good | ~shown
            missed = missed + ~(good | (cut_off[i] & ~inside))
            left = missed <= allowed
            points, seen, missed = points[left], seen[left], missed[left]
        if "known" in views:
            points = points[seen >= len(views["viewmats"]) / 2]
        kept.append(points)
        total += len(points)
        if total >= count:
            return torch.cat(kept)[:count]
    raise RuntimeError(f"Only {total} starting points found inside the outline")


def scene_scale(viewmats):
    """How far the cameras spread, which the 3DGS training rules use as their unit of size."""
    origins = torch.linalg.inv(viewmats)[:, :3, 3]
    return ((origins - origins.mean(0)).norm(dim=1).max() * 1.1).item()


class Trainer:
    """Optimizes a splat with the original 3DGS learning rates and rules for adding Gaussians."""

    def __init__(self, splat, steps, scale, shape_rate=1.0, grow_steps=None):
        """shape_rate below 1 slows down everything but the base colour; 0 freezes it.

        Gaussians are added during the first half, or the first grow_steps if that is shorter.
        """
        from gsplat import DefaultStrategy

        self.splat = torch.nn.ParameterDict({k: v.detach().clone() for k, v in splat.items()})
        rates = {"means": 1.6e-4 * scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
                 "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
        rates = {k: rate if k == "sh0" else rate * shape_rate for k, rate in rates.items()}
        self.optimizers = {
            k: torch.optim.Adam([{"params": self.splat[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in rates.items()
        }
        self.decay = torch.optim.lr_scheduler.ExponentialLR(self.optimizers["means"], gamma=0.01 ** (1 / steps))
        self.strategy = DefaultStrategy(refine_stop_iter=min(steps // 2, grow_steps or steps))
        self.strategy.check_sanity(self.splat, self.optimizers)
        self.state = self.strategy.initialize_state(scene_scale=scale)
        self.steps, self.done, self.start = steps, 0, time.time()

    def draw(self, viewmat, K, size, background, sh_degree=None):
        image, alpha, self.info = render(self.splat, viewmat, K, size, background, sh_degree)
        return image, alpha

    def update(self, loss, log_every=1000):
        """One step, for a loss computed from the last picture drawn."""
        arguments = (self.splat, self.optimizers, self.state, self.done, self.info)
        self.strategy.step_pre_backward(*arguments)
        loss.backward()
        self.strategy.step_post_backward(*arguments, packed=False)
        for optimizer in self.optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        self.decay.step()
        self.done += 1
        if self.done % log_every == 0 or self.done == self.steps:
            print(f"step {self.done}: loss {loss.item():.4f}, {len(self.splat['means']):,} Gaussians, "
                  f"{time.time() - self.start:.0f} s", flush=True)


def image_loss(image, target):
    return 0.8 * (image - target).abs().mean() + 0.2 * (1 - ssim(image, target))


def shuffled(count, steps):
    """Indices that go through every view once, in random order, before repeating."""
    order = []
    for _ in range(steps):
        if not order:
            order = torch.randperm(count).tolist()
        yield order.pop()


def first_splat(views, points, sh_degree, seed=0, agree=1.0, close_ups=False):
    """Grey Gaussians that fill the subject's outline."""
    means = starting_points(views, points, seed, agree, close_ups)
    nearest = torch.cat([torch.cdist(chunk, means).topk(4, largest=False).values[:, 1:] for chunk in means.split(2000)])
    return {
        "means": means,
        "scales": nearest.mean(1, keepdim=True).clamp_min(1e-6).log().repeat(1, 3),
        "quats": torch.nn.functional.normalize(torch.randn(points, 4, device=DEVICE), dim=1),
        "opacities": torch.full((points,), 0.1, device=DEVICE).logit(),
        "sh0": torch.zeros(points, 1, 3, device=DEVICE),
        "shN": torch.zeros(points, (sh_degree + 1) ** 2 - 1, 3, device=DEVICE),
    }


def load_enlarged(folder, views):
    """The larger versions, as bytes to save memory."""
    paths = sorted(Path(folder).glob("*.png"))
    if len(paths) != len(views["color"]):
        raise ValueError(f"{len(paths)} pictures in {folder}, expected {len(views['color'])}")
    pictures = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()) for p in paths])
    if pictures.shape[1] != pictures.shape[2] or pictures.shape[1] % views["size"]:
        raise ValueError(f"The pictures in {folder} are not a whole number of times larger than {views['size']} pixels")
    return pictures.to(DEVICE)


def fit_large(views, size, steps, points, pictures=None, sh_degree=3, sh_every=1000, log_every=1000, seed=0, close_ups=False):
    """Fit a splat that is drawn at a larger size than the images and reduced to compare it with them."""
    torch.manual_seed(seed)
    trainer = Trainer(first_splat(views, points, sh_degree, seed, close_ups=close_ups), steps, scene_scale(views["viewmats"]))
    small, factor = views["size"], size // views["size"]
    enlarge = torch.tensor([factor, factor, 1.0], device=DEVICE)[:, None]
    for step, i in enumerate(shuffled(len(views["color"]), steps)):
        background = torch.rand(3, device=DEVICE) if pictures is None else torch.ones(3, device=DEVICE)
        image, alpha = trainer.draw(views["viewmats"][i], views["Ks"][i] * enlarge, size, background,
                                    min(step // sh_every, sh_degree))
        reduced = torch.cat([image, alpha], -1).reshape(small, factor, small, factor, 4).mean(dim=(1, 3))
        original = torch.cat([views["color"][i] + (1 - views["alpha"][i]) * background, views["alpha"][i]], -1)
        if pictures is None:
            loss = image_loss(reduced[..., :3], original[..., :3])
        else:
            loss = image_loss(image, pictures[i].float() / 255) + (reduced - original).abs().mean()
        trainer.update(loss, log_every)
    return trainer.splat


def fit(views, steps, points, sh_degree=3, sh_every=1000, log_every=1000, seed=0, close_ups=False):
    torch.manual_seed(seed)
    trainer = Trainer(first_splat(views, points, sh_degree, seed, close_ups=close_ups), steps, scene_scale(views["viewmats"]))
    for step, i in enumerate(shuffled(len(views["color"]), steps)):
        # A new background each time, so transparency cannot hide in one colour.
        background = torch.rand(3, device=DEVICE)
        target = views["color"][i] + (1 - views["alpha"][i]) * background
        image, _ = trainer.draw(views["viewmats"][i], views["Ks"][i], views["size"], background,
                                min(step // sh_every, sh_degree))
        if "known" in views:
            image = torch.where(views["known"][i], image, target)
        trainer.update(image_loss(image, target), log_every)
    return trainer.splat


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", help="folder made by data/rocketbox/render.py")
    parser.add_argument("output", help=".ply to write")
    parser.add_argument("--set", default="train", help="views to fit, e.g. one for transforms_one.json (default: train)")
    parser.add_argument("--size", type=int, help="reduce the images to this many pixels")
    parser.add_argument("--steps", type=int, default=15_000)
    parser.add_argument("--points", type=int, default=10_000)
    parser.add_argument("--close-ups", action="store_true", help="some views show only a part of the subject")
    parser.add_argument("--draw-size", type=int, help="e.g. 1024 for images of 256 pixels")
    parser.add_argument("--enlarged", help="folder with a larger version of each image, from an upscaler")
    parser.add_argument("--seed", type=int, default=0, help="another number starts from other points, to see what is chance")
    args = parser.parse_args()
    views = load_views(args.data, args.set, args.size)
    pictures = load_enlarged(args.enlarged, views) if args.enlarged else None
    size = pictures.shape[1] if args.enlarged else args.draw_size or views["size"]
    if size % views["size"]:
        parser.error(f"--draw-size must be a multiple of {views['size']}")
    if size > views["size"]:
        splat = fit_large(views, size, args.steps, args.points, pictures, seed=args.seed, close_ups=args.close_ups)
    else:
        splat = fit(views, args.steps, args.points, seed=args.seed, close_ups=args.close_ups)
    save_ply(args.output, splat)


if __name__ == "__main__":
    main()
