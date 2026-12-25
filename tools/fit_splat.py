"""Fit a standard 3DGS splat to the `train` views of a rendered test set.

The images can be reduced first (--size 256) to make the kind of low-resolution splat that needs
upscaling. The splat starts from random points inside the visible outline, so nothing from the
original 3D model leaks in beyond the images themselves.
"""
import argparse
import time

import torch
from splats import DEVICE, load_views, render, save_ply, ssim


def starting_points(views, count, seed=0):
    """Random points that fall inside the subject's outline in every view."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    c2w = torch.linalg.inv(views["viewmats"])
    origins, axes = c2w[:, :3, 3], c2w[:, :3, 2]
    # Point closest to all the cameras' viewing axes, then a cube as wide as one camera sees there.
    project = torch.eye(3, device=DEVICE)[None] - axes[:, :, None] * axes[:, None, :]
    center = torch.linalg.solve(project.sum(0), (project @ origins[:, :, None]).sum(0))[:, 0]
    reach = (origins - center).norm(dim=1).max() * torch.tan(torch.tensor(views["fov"] / 2))
    kept, total = [], 0
    for _ in range(200):
        points = center + (torch.rand(200_000, 3, device=DEVICE, generator=generator) * 2 - 1) * reach
        for viewmat, alpha in zip(views["viewmats"], views["alpha"]):
            cam = points @ viewmat[:3, :3].T + viewmat[:3, 3]
            uv = (cam @ views["K"].T)[:, :2] / cam[:, 2:]
            xy = uv.floor().long()
            inside = ((xy >= 0) & (xy < views["size"])).all(dim=1) & (cam[:, 2] > 0)
            xy = xy.clamp(0, views["size"] - 1)
            points = points[inside & (alpha[xy[:, 1], xy[:, 0], 0] > 0.5)]
        kept.append(points)
        total += len(points)
        if total >= count:
            return torch.cat(kept)[:count], (origins - origins.mean(0)).norm(dim=1).max() * 1.1
    raise RuntimeError(f"Only {total} starting points found inside the outline")


def fit(views, steps, points, sh_degree=3, sh_every=1000, log_every=1000, seed=0):
    from gsplat import DefaultStrategy

    torch.manual_seed(seed)
    means, scene_scale = starting_points(views, points, seed)
    scene_scale = scene_scale.item()
    nearest = torch.cat([torch.cdist(chunk, means).topk(4, largest=False).values[:, 1:] for chunk in means.split(2000)])
    splat = torch.nn.ParameterDict(
        {
            "means": means,
            "scales": nearest.mean(1, keepdim=True).clamp_min(1e-6).log().repeat(1, 3),
            "quats": torch.nn.functional.normalize(torch.randn(points, 4, device=DEVICE), dim=1),
            "opacities": torch.full((points,), 0.1, device=DEVICE).logit(),
            "sh0": torch.zeros(points, 1, 3, device=DEVICE),
            "shN": torch.zeros(points, (sh_degree + 1) ** 2 - 1, 3, device=DEVICE),
        }
    )
    # Learning rates of the original 3DGS paper.
    rates = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
             "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": splat[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in rates.items()}
    decay = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1 / steps))
    strategy = DefaultStrategy(refine_stop_iter=steps // 2)
    strategy.check_sanity(splat, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    order, start = [], time.time()
    for step in range(steps):
        if not order:
            order = torch.randperm(len(views["color"])).tolist()
        i = order.pop()
        # A new background each time, so transparency cannot hide in one colour.
        background = torch.rand(3, device=DEVICE)
        target = views["color"][i] + (1 - views["alpha"][i]) * background
        image, _, info = render(splat, views["viewmats"][i], views["K"], views["size"], background,
                                min(step // sh_every, sh_degree))
        strategy.step_pre_backward(splat, optimizers, state, step, info)
        l1 = (image - target).abs().mean()
        (0.8 * l1 + 0.2 * (1 - ssim(image, target))).backward()
        strategy.step_post_backward(splat, optimizers, state, step, info, packed=False)
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        decay.step()
        if (step + 1) % log_every == 0 or step + 1 == steps:
            print(f"step {step + 1}: L1 {l1.item():.4f}, {len(splat['means']):,} Gaussians, "
                  f"{time.time() - start:.0f} s", flush=True)
    return splat


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", help="folder made by data/rocketbox/render.py")
    parser.add_argument("output", help=".ply to write")
    parser.add_argument("--size", type=int, help="reduce the images to this many pixels")
    parser.add_argument("--steps", type=int, default=15_000)
    parser.add_argument("--points", type=int, default=10_000)
    args = parser.parse_args()
    save_ply(args.output, fit(load_views(args.data, "train", args.size), args.steps, args.points))


if __name__ == "__main__":
    main()
