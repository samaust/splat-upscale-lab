"""Fit one splat to several clips of the same person that do not agree perfectly.

    python tools/fit_clips.py DATA OUT.ply

DATA comes from methods/multi_orbit/find_cameras.py. An AI model that makes each clip on its own draws the person a
little differently every time: another shade, a hand two centimetres lower. A splat fitted to all of them averages this
into blur. Here the orbit counts as true, and each other clip gets its own small correction, learned with the splat:

  colour     one change of all colours, for example warmer
  position   one turn and shift of the whole person
  bend       a smooth displacement that differs from place to place, for the hand

Near eye level the orbit shows everything already. There the other clips are left out (--from-height), and half of the
training goes to the orbit (--orbit-share). Otherwise their many frames outvote it and blur the face.

The corrections are only used to compare with the clip. The .ply holds the person of the orbit. OUT.md tells how well
frames are predicted that were left out, for each clip, and how large the corrections are.
"""
import argparse
import json
from pathlib import Path

import torch
from compare_splats import subject_box
from fit_splat import Trainer, first_splat, image_loss, scene_scale, shuffled
from splats import DEVICE, load_views, render, save_ply
from turning import quaternion, rotate, times

PARTS = ("colour", "position", "bend")


class Correction(torch.nn.Module):
    """How one clip differs from the orbit."""

    def __init__(self, low, high, spacing=0.12, parts=PARTS):
        super().__init__()
        self.low, self.high, self.parts = low, high, parts
        # A grid of displacements over the person, at least 2 in each direction. In between they blend.
        nodes = [max(2, round(float(length) / spacing) + 1) for length in (high - low)]
        self.colour = torch.nn.Parameter(torch.zeros(3, 4, device=DEVICE))
        self.turn = torch.nn.Parameter(torch.zeros(3, device=DEVICE))
        self.shift = torch.nn.Parameter(torch.zeros(3, device=DEVICE))
        self.grid = torch.nn.Parameter(torch.zeros(1, 3, *reversed(nodes), device=DEVICE))

    def rates(self, scale, faster=1.0):
        """Parameters with their learning rates. `scale` is the size of the scene in metres."""
        rates = {"colour": [(self.colour, 1e-3)], "position": [(self.turn, 1e-4), (self.shift, 5e-5 * scale)],
                 "bend": [(self.grid, 1e-4 * scale)]}
        rates = {part: [(parameter, faster * rate) for parameter, rate in pairs] for part, pairs in rates.items()}
        return [{"params": [parameter], "lr": rate} for part in self.parts for parameter, rate in rates[part]]

    def bent(self, points):
        """The displacement at each point."""
        where = (points - self.low) / (self.high - self.low) * 2 - 1
        sampled = torch.nn.functional.grid_sample(self.grid, where[None, None, None], align_corners=True, padding_mode="border")
        return sampled[0, :, 0, 0].T

    def place(self, means, quats):
        """The Gaussians as this clip shows them."""
        if "bend" in self.parts:
            means = means + self.bent(means)
        if "position" in self.parts:
            turn, middle = quaternion(self.turn), (self.low + self.high) / 2
            means, quats = rotate(turn, means - middle) + middle + self.shift, times(turn, quats)
        return means, quats

    def paint(self, picture, alpha):
        """A picture on black in the colours of this clip."""
        if "colour" not in self.parts:
            return picture
        return picture + picture @ self.colour[:, :3].T + alpha * self.colour[:, 3]

    def effort(self):
        """Corrections stay as small and as smooth as the clip allows."""
        total = 0.05 * (self.colour**2).sum() + 0.1 * (self.turn**2).sum() + 0.1 * (self.shift**2).sum()
        rough = sum((self.grid.diff(dim=d) ** 2).mean() for d in (2, 3, 4))
        return total + 1.0 * (self.grid**2).mean() + 3.0 * rough

    @torch.no_grad()
    def size(self, means):
        """How far this moves the points, in metres, and the largest change of a colour from 0 to 1."""
        quats = torch.tensor([[1.0, 0, 0, 0]], device=means.device).expand(len(means), 4)
        moved = (self.place(means, quats)[0] - means).norm(dim=1)
        corners = torch.cartesian_prod(*[torch.tensor([0.0, 1.0], device=means.device)] * 3)
        changed = (self.paint(corners, torch.ones(8, 1, device=means.device)) - corners).abs().max()
        return moved.mean().item(), moved.quantile(0.99).item(), changed.item()


def nudged(viewmat, nudge):
    """A camera turned and shifted a little: 3 numbers in radians and 3 in metres."""
    x, y, z = nudge[:3]
    zero = torch.zeros_like(x)
    turn = torch.linalg.matrix_exp(torch.stack([zero, -z, y, z, zero, -x, -y, x, zero]).reshape(3, 3))
    top = torch.cat([turn @ viewmat[:3, :3], (turn @ viewmat[:3, 3] + nudge[3:])[:, None]], 1)
    return torch.cat([top, viewmat[3:]])


def draw(splat, correction, views, i, background, sh_degree=None, nudge=None):
    """View i of the splat, as its clip would show it. Returns the picture and gsplat's info."""
    viewmat = views["viewmats"][i] if nudge is None else nudged(views["viewmats"][i], nudge)
    if correction is not None:
        means, quats = correction.place(splat["means"], splat["quats"])
        splat = {**splat, "means": means, "quats": quats}
    picture, alpha, info = render(splat, viewmat, views["Ks"][i], views["size"], torch.zeros(3, device=DEVICE), sh_degree)
    if correction is not None:
        picture = correction.paint(picture, alpha)
    return picture + (1 - alpha) * background, info


def fit(views, clips, steps, points, parts=PARTS, sh_degree=1, first="orbit", used=None, log_every=1000, seed=0, spacing=0.12, faster=1.0,
        first_share=0.0, steady=0.0):
    """The splat, and a correction for each clip except the first. `used` are the views to fit. `faster` is for the
    learning rates of the corrections, when there are few steps. With `first_share`, the first clip gets this part of
    the steps, however few frames it has. `steady` is a learning rate for small corrections of each camera."""
    torch.manual_seed(seed)
    used = list(range(len(clips))) if used is None else used
    chosen = {k: v[used] if k in ("viewmats", "Ks", "alpha", "color", "known") else v for k, v in views.items()}
    splat = first_splat(chosen, points, sh_degree, seed, agree=0.95)
    margin = 0.05 * (splat["means"].amax(0) - splat["means"].amin(0)).max()
    low, high = splat["means"].amin(0) - margin, splat["means"].amax(0) + margin
    scale = scene_scale(chosen["viewmats"])
    trainer = Trainer(splat, steps, scale)
    corrections = {clip: Correction(low, high, spacing, parts) for clip in dict.fromkeys(clips) if clip != first} if parts else {}
    # One optimizer each: Adam leaves a clip alone that was not drawn.
    optimizers = {clip: torch.optim.Adam(c.rates(scale, faster)) for clip, c in corrections.items()}
    decays = [torch.optim.lr_scheduler.ExponentialLR(o, 0.05 ** (1 / steps)) for o in optimizers.values()]
    nudges = [torch.zeros(6, device=DEVICE, requires_grad=True) for _ in clips]
    aims = [torch.optim.Adam([n], lr=steady) for n in nudges] if steady else None
    if first_share:
        groups = [[i for i in used if (clips[i] == first) == wanted] for wanted in (True, False)]
        turns = [shuffled(len(group), steps) if group else None for group in groups]

    def views_in_turn():
        if not first_share or None in turns:
            yield from (used[n] for n in shuffled(len(used), steps))
            return
        for _ in range(steps):
            k = int(torch.rand(()).item() >= first_share)
            yield groups[k][next(turns[k])]

    for step, i in enumerate(views_in_turn()):
        # First a rough shape that all clips share, then what sets them apart.
        correction = corrections.get(clips[i]) if step >= steps // 30 else None
        background = torch.rand(3, device=DEVICE)
        target = views["color"][i] + (1 - views["alpha"][i]) * background
        picture, trainer.info = draw(trainer.splat, correction, views, i, background, 0 if step < steps // 6 else sh_degree,
                                     nudges[i] if aims else None)
        if "known" in views:
            picture = torch.where(views["known"][i], picture, target)
        loss = image_loss(picture, target)
        if correction is not None:
            loss = loss + correction.effort()
        if aims:
            loss = loss + 0.1 * (nudges[i] ** 2).sum()
        trainer.update(loss, log_every)
        if aims:
            aims[i].param_groups[0]["lr"] = steady * 0.05 ** (step / steps)
            aims[i].step()
            aims[i].zero_grad(set_to_none=True)
        if correction is not None:
            optimizers[clips[i]].step()
            optimizers[clips[i]].zero_grad(set_to_none=True)
        for decay in decays:
            decay.step()
    return {k: v.detach() for k, v in trainer.splat.items()}, corrections


@torch.no_grad()
def predict(splat, corrections, views, clips, kept):
    """PSNR around the person on frames that were not used, for each clip."""
    white, scores = torch.ones(3, device=DEVICE), {}
    for i in kept:
        picture, _ = draw(splat, corrections.get(clips[i]), views, i, white)
        target = views["color"][i] + (1 - views["alpha"][i]) * white
        if "known" in views:
            picture = torch.where(views["known"][i], picture, target)
        y0, y1, x0, x1 = subject_box(views["alpha"][i])
        error = ((picture.clamp(0, 1) - target)[y0:y1, x0:x1] ** 2).mean()
        scores.setdefault(clips[i], []).append(-10 * torch.log10(error).item())
    return {clip: sum(values) / len(values) for clip, values in scores.items()}


def report(clips, scores, corrections, means):
    lines = ["| Clip | Frames left out, PSNR | Moved, mean | Moved, 1 in 100 | Largest change of a colour |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for clip in dict.fromkeys(clips):
        psnr = f"{scores[clip]:.1f}" if clip in scores else ""
        if clip in corrections:
            mean, most, colour = corrections[clip].size(means)
            lines.append(f"| {clip} | {psnr} | {100 * mean:.1f} cm | {100 * most:.1f} cm | {100 * colour:.0f} % |")
        else:
            lines.append(f"| {clip} | {psnr} | | | |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("output", help=".ply to write")
    parser.add_argument("--set", default="clips", help="the views, from transforms_SET.json (default: clips)")
    parser.add_argument("--correct", nargs="*", choices=PARTS, default=PARTS, help="nothing after it: no corrections")
    parser.add_argument("--only", nargs="+", metavar="CLIP", help="use only these clips, for example orbit")
    parser.add_argument("--keep", type=int, default=8, help="leave out one frame in so many for scoring, 0 for none")
    parser.add_argument("--orbit-share", type=float, default=0.5, help="part of the training for the orbit, 0 for as many as it has frames")
    parser.add_argument("--from-height", type=float, default=30, help="use a vertical clip only this many degrees above and below")
    parser.add_argument("--steady", type=float, default=1e-4, help="learning rate for small corrections of each camera, 0 for none")
    parser.add_argument("--steps", type=int, default=15_000)
    parser.add_argument("--points", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--harmonics", type=int, default=1, help="degree of the view-dependent colours")
    args = parser.parse_args(argv)
    clips = [f.get("clip", "orbit") for f in json.loads((Path(args.data) / f"transforms_{args.set}.json").read_text())["frames"]]
    views = load_views(args.data, args.set)
    away = torch.linalg.inv(views["viewmats"])[:, :3, 3]
    heights = torch.rad2deg(torch.atan2(away[:, 2], away[:, :2].norm(dim=1))).abs().tolist()
    rows = [i for i, clip in enumerate(clips) if (not args.only or clip in args.only) and
            (clip == "orbit" or heights[i] >= args.from_height)]
    kept = rows[args.keep // 2::args.keep] if args.keep else []
    splat, corrections = fit(views, clips, args.steps, args.points, args.correct, args.harmonics,
                             used=[i for i in rows if i not in set(kept)],
                             first_share=args.orbit_share, steady=args.steady, seed=args.seed)
    save_ply(args.output, splat)
    text = report([clips[i] for i in rows], predict(splat, corrections, views, clips, kept), corrections, splat["means"])
    Path(args.output).with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
