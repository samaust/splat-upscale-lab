"""Refit a splat to sharper pictures, without losing what the original one got right.

    python tools/refine_splat.py low.ply better.ply body_orbit=body_upscaled head_orbit=head_upscaled
    python tools/refine_splat.py low.ply better.ply body_orbit --photos DATA/closeup --photo-count 3

ORBIT is a folder made by orbit_frames.py. ORBIT=ENLARGED adds a folder with the same frames,
enlarged. The result has to look like the enlarged frames and, once reduced again, still match the
original ones. ORBIT alone only asks for the second. That keeps colours, outline and shape from
drifting. --photos adds real close-ups with known or roughly known cameras.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from fit_splat import Trainer, image_loss, scene_scale
from PIL import Image
from splats import DEVICE, load_ply, load_views, rasterize, save_ply


def load_pair(orbit, enlarged=None, size=1024):
    """The original frames, plus the enlarged ones as bytes to save memory."""
    views = load_views(orbit, "frames")
    if enlarged is None:
        return {**views, "high": None, "high_size": size, "high_K": enlarged_camera(views, size)}
    paths = sorted(Path(enlarged).glob("*.png"))
    if len(paths) != len(views["color"]):
        raise ValueError(f"{len(paths)} enlarged frames in {enlarged}, expected {len(views['color'])}")
    high = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()) for p in paths])
    size = high.shape[1]
    if high.shape[2] != size or size % views["size"]:
        raise ValueError(f"{enlarged} has {high.shape[2]}x{size} frames; expected a multiple of {views['size']}")
    return {**views, "high": high.to(DEVICE), "high_size": size, "high_K": enlarged_camera(views, size)}


def enlarged_camera(views, size):
    K = views["K"] * (size / views["size"])
    K[2, 2] = 1
    return K


def load_photos(folder, count=None):
    """The first `count` pictures of a rendered set, e.g. DATA/closeup with DATA/transforms_closeup.json.

    A "share" for each picture in that file sets how often it is used. Without it, all count the same.
    """
    folder = Path(folder)
    views = load_views(folder.parent, folder.name)
    count = count or len(views["color"])
    views = {**views, **{k: views[k][:count] for k in ("color", "alpha", "viewmats", "Ks")}}
    shares = [f.get("share") for f in json.loads((folder.parent / f"transforms_{folder.name}.json").read_text())["frames"]]
    return {**views, "share": torch.tensor(shares[:count])} if all(shares) else views


class CameraCorrection(torch.nn.Module):
    """A small learned rotation and shift for each photo, for cameras that are only roughly known."""

    def __init__(self, viewmats, pivot):
        super().__init__()
        self.viewmats, self.pivot = viewmats, pivot  # turning around the subject, not the camera, is stabler
        self.turn = torch.nn.Parameter(torch.zeros(len(viewmats), 3, device=DEVICE))
        self.shift = torch.nn.Parameter(torch.zeros(len(viewmats), 3, device=DEVICE))

    def forward(self, i):
        x, y, z = self.turn[i]
        zero = torch.zeros_like(x)
        rotation = torch.linalg.matrix_exp(torch.stack([zero, -z, y, z, zero, -x, -y, x, zero]).reshape(3, 3))
        change = torch.eye(4, device=DEVICE)
        change = torch.cat([torch.cat([rotation, (self.pivot - rotation @ self.pivot + self.shift[i])[:, None]], 1), change[3:]])
        return self.viewmats[i] @ change


def reduce(image, factor):
    size = image.shape[0] // factor
    return image.reshape(size, factor, size, factor, -1).mean(dim=(1, 3))


GROW_STEPS = 3000  # 3DGS then makes everything see-through for a moment, after which a refit can grow without end


def refine(splat, pairs, steps, original_weight=1.0, perceptual=None, perceptual_weight=0.0, crop=256, log_every=1000,
           photos=None, photo_share=0.5, correct_cameras=False, shape_rate=1.0, seed=0):
    torch.manual_seed(seed)
    white = torch.ones(3, device=DEVICE)
    trainer = Trainer(splat, steps, scene_scale(pairs[0]["viewmats"]), shape_rate, GROW_STEPS)
    frames = [(p, i) for p in pairs for i in range(len(p["viewmats"]))]
    cameras = optimizer = None
    if photos and correct_cameras:
        cameras = CameraCorrection(photos["viewmats"], looked_at(photos["viewmats"]))
        optimizer = torch.optim.Adam(cameras.parameters(), lr=2e-4)

    def sharpness_loss(image, target):
        loss = image_loss(image, target)
        if perceptual:
            y, x = torch.randint(0, len(image) - crop + 1, (2,)).tolist()
            loss = loss + perceptual_weight * perceptual(image[y:y + crop, x:x + crop], target[y:y + crop, x:x + crop])
        return loss

    for _ in range(steps):
        if photos and torch.rand(()).item() < photo_share:
            i = (torch.multinomial(photos["share"], 1) if "share" in photos else torch.randint(len(photos["viewmats"]), ())).item()
            viewmat = cameras(i) if cameras else photos["viewmats"][i]
            image, _ = trainer.draw(viewmat, photos["Ks"][i], photos["size"], white)
            loss = sharpness_loss(image, photos["color"][i] + 1 - photos["alpha"][i])
        else:
            views, i = frames[torch.randint(len(frames), ()).item()]
            size = views["high_size"]
            image, alpha = trainer.draw(views["viewmats"][i], views["high_K"], size, white)
            loss = 0
            if views["high"] is not None:
                loss = sharpness_loss(image, views["high"][i].float() / 255)
            both = torch.cat([image - (1 - alpha) * white, alpha], dim=-1)
            original = torch.cat([views["color"][i], views["alpha"][i]], dim=-1)
            loss = loss + original_weight * (reduce(both, size // views["size"]) - original).abs().mean()
        trainer.update(loss, log_every)
        if optimizer:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    if cameras:
        print(f"Cameras corrected by up to {torch.rad2deg(cameras.turn.norm(dim=1).max()).item():.2f} degrees "
              f"and {cameras.shift.norm(dim=1).max().item() * 100:.2f} cm")
    return trainer.splat


def looked_at(viewmats):
    """The point the cameras look at, or 1.7 m ahead when there is only one."""
    c2w = torch.linalg.inv(viewmats)
    origins, axes = c2w[:, :3, 3], c2w[:, :3, 2]
    if len(viewmats) == 1:
        return origins[0] + 1.7 * axes[0]
    project = torch.eye(3, device=DEVICE)[None] - axes[:, :, None] * axes[:, None, :]
    return torch.linalg.solve(project.sum(0), (project @ origins[:, :, None]).sum(0))[:, 0]


def disturb(viewmats, degrees, centimetres, seed=0):
    """Cameras moved by random errors of a given size, to imitate positions estimated from photos."""
    generator = torch.Generator().manual_seed(seed)
    moved = CameraCorrection(viewmats, looked_at(viewmats))
    with torch.no_grad():
        for parameter, size in ((moved.turn, np.radians(degrees)), (moved.shift, centimetres / 100)):
            direction = torch.nn.functional.normalize(torch.randn(parameter.shape, generator=generator), dim=1)
            parameter.copy_(direction.to(DEVICE) * size)
        return torch.stack([moved(i) for i in range(len(viewmats))])


def seen_by(splat, views):
    """For each Gaussian: how large one pixel is there in the sharpest of the (viewmat, K, size) that see it (infinite if
    none does), and the direction in which those views look at it."""
    sizes = torch.full((len(splat["means"]),), torch.inf, device=DEVICE)
    directions = torch.zeros_like(splat["means"])
    quats = torch.nn.functional.normalize(splat["quats"], dim=1)
    for viewmat, K, size in views:
        # How much a Gaussian adds to a picture is the slope of the picture's sum with respect to its colour.
        colors = torch.zeros(len(sizes), 3, device=DEVICE, requires_grad=True)
        image, _, _ = rasterize(splat["means"], quats, splat["scales"].exp(), torch.sigmoid(splat["opacities"]), colors,
                                viewmat, K, size, size, torch.zeros(3, device=DEVICE))
        image[..., 0].sum().backward()
        seen = colors.grad[:, 0] > 0.5
        depth = splat["means"] @ viewmat[2, :3] + viewmat[2, 3]
        sizes = torch.where(seen, torch.minimum(sizes, depth / K[0, 0]), sizes)
        eye = -viewmat[:3, :3].T @ viewmat[:3, 3]
        directions += seen[:, None] * torch.nn.functional.normalize(splat["means"] - eye, dim=1)
    return sizes, torch.nn.functional.normalize(directions, dim=1)


def thin_out(splat, cells, depths, directions):
    """Joins the Gaussians that share a box of space, `cells` wide and `depths` deep as seen from `directions`.

    Returns the splat and which Gaussians stand for the rest.
    """
    order = torch.argsort(splat["opacities"], descending=True)
    splat, cells, depths = {k: v[order] for k, v in splat.items()}, cells[order], depths[order]
    ways = (2 * directions[order]).round()  # one of a few directions, so that neighbours use the same boxes
    ahead = torch.nn.functional.normalize(ways, dim=1)
    least = torch.nn.functional.one_hot(ahead.abs().argmin(dim=1), 3).to(ahead.dtype)
    right = torch.nn.functional.normalize(torch.linalg.cross(ahead, least), dim=1)
    down = torch.linalg.cross(ahead, right)
    at = [torch.floor((splat["means"] * axis).sum(1) / size) for axis, size in ((right, cells), (down, cells), (ahead, depths))]
    places = torch.cat([ways, torch.stack([*at, cells.log().mul(4).round()], dim=1)], dim=1)
    _, place = torch.unique(places.long(), dim=0, return_inverse=True)
    count = int(place.max()) + 1
    first = torch.full((count,), len(place), device=place.device).scatter_reduce(
        0, place, torch.arange(len(place), device=place.device), "amin")
    alpha = torch.sigmoid(splat["opacities"])
    together = torch.zeros(count, device=alpha.device).index_add(0, place, alpha)
    joined = {k: v[first] for k, v in splat.items()}
    for k in ("means", "sh0", "shN"):  # the average place and colour, and together as opaque as one behind the other
        share = (alpha / together[place]).reshape(-1, *[1] * (splat[k].dim() - 1))
        joined[k] = torch.zeros_like(joined[k]).index_add(0, place, splat[k] * share)
    see_through = torch.zeros(count, device=alpha.device).index_add(0, place, torch.log1p(-alpha.clamp(max=0.999)))
    joined["opacities"] = torch.logit(-torch.expm1(see_through), eps=1e-3)
    return joined, order[first]


@torch.no_grad()
def cut_finer(splat, limits, directions, most=3_000_000, depth=0.0):
    """Cuts Gaussians in two along their longest side until none is wider than its limit, as seen from `directions`.

    A refit can only show detail as fine as the Gaussians it starts with: 3DGS adds more where the pictures disagree a lot,
    which pores and cloth do not. A copy of each Gaussian that is cut stays just behind the pieces: without this lining,
    the background shines through the gaps in new views. Three things keep the number small: sides that point away from the
    viewer are made shorter instead of cut, pieces in the same place are joined, because the Gaussians of a splat overlap
    many times, and faint Gaussians stay whole. Never adds more than `most`. A larger `depth`, counted in limits, also joins
    pieces that lie behind each other.
    """
    splat = {k: v.detach().clone() for k, v in splat.items()}
    limits = torch.where(torch.sigmoid(splat["opacities"]) < 0.05, torch.inf, limits)
    width = splat["scales"].exp().max(dim=1).values
    wide = width > limits
    lining = {k: v[wide].clone() for k, v in splat.items()}
    lining["means"] += directions[wide] * width[wide, None]
    whole = {k: v[~wide] for k, v in splat.items()}
    cut, limits, directions = {k: v[wide] for k, v in splat.items()}, limits[wide], directions[wide]
    while True:
        width, side = cut["scales"].exp().max(dim=1)
        wide = width > limits
        count = int(wide.sum())
        w, x, y, z = torch.nn.functional.normalize(cut["quats"], dim=1).unbind(1)
        axes = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=1).reshape(-1, 3, 3)
        rows = torch.arange(len(width), device=width.device)
        axis = axes[rows, :, side]
        deep = wide & ((axis * directions).sum(1).abs() > 0.7)
        halve = wide & ~deep
        too_many = len(width) + int(halve.sum()) + len(lining["means"]) > most
        if too_many:
            print(f"Stopped cutting at {len(width):,} pieces: {count:,} are still too wide")
        if too_many or not count:
            return {k: torch.cat([whole[k], cut[k], lining[k]]) for k in splat}
        cut["scales"][rows[wide], side[wide]] += math.log(0.6)
        # Two pieces of 0.6 times the width, 1.4 times the width apart and a little fainter, look about like the whole.
        cut["opacities"][halve] = torch.logit(0.85 * torch.sigmoid(cut["opacities"][halve]), eps=1e-4)
        step = axis[halve] * 0.7 * width[halve, None]
        twins = {k: v[halve].clone() for k, v in cut.items()}
        cut["means"][halve] += step
        twins["means"] -= step
        cut = {k: torch.cat([v, twins[k]]) for k, v in cut.items()}
        limits, directions = (torch.cat([v, v[halve]]) for v in (limits, directions))
        cells = 1.3 * cut["scales"].exp().max(dim=1).values
        cut, kept = thin_out(cut, cells, torch.maximum(cells, depth * limits), directions)
        limits, directions = limits[kept], directions[kept]


def facing(normals):
    """Quaternions that turn the third axis of a Gaussian towards `normals`."""
    w = 1 + normals[:, 2]
    turned = torch.stack([w, -normals[:, 1], normals[:, 0], torch.zeros_like(w)], dim=1)
    turned[w < 1e-4] = torch.tensor([0.0, 1, 0, 0], device=normals.device)  # straight down
    return torch.nn.functional.normalize(turned, dim=1)


@torch.no_grad()
def lay_surface(splat, photos, spacing, center, radius):
    """Covers the head with a layer of small flat Gaussians, one for every `spacing` pixels of the photo that sees it best.

    AnchorSplat and 3DGS show skin as a fog of large faint Gaussians. Cutting those makes millions of small ones at every
    depth, which show pores but also crumble. The new layer lies where the photos see the fog, and has their colours. The
    fog stays behind it as a lining, and as it is where there is no clear surface, such as at the ends of hair.
    """
    center, step, size = torch.tensor(center, device=DEVICE), max(round(spacing), 1), photos["size"]
    quats, alpha_of = torch.nn.functional.normalize(splat["quats"], dim=1), torch.sigmoid(splat["opacities"])
    pool = torch.nn.functional.avg_pool2d
    maps = []
    for i, (viewmat, K) in enumerate(zip(photos["viewmats"], photos["Ks"])):
        depth = splat["means"] @ viewmat[2, :3] + viewmat[2, 3]
        image, alpha, _ = rasterize(splat["means"], quats, splat["scales"].exp(), alpha_of, depth[:, None].repeat(1, 3),
                                    viewmat, K, size, size, torch.zeros(3, device=DEVICE))
        solid = (alpha[..., 0] > 0.95) & (photos["alpha"][i][..., 0] > 0.99)
        small = [pool(m[None, None], step)[0, 0] for m in (image[..., 0] / alpha[..., 0].clamp(min=1e-3), solid.float())]
        color = pool((photos["color"][i] + 1 - photos["alpha"][i]).permute(2, 0, 1)[None], step)[0].permute(1, 2, 0)
        n = len(small[0])
        # A smooth depth, for a calm surface; only of what is solid.
        weight = (small[1] > 0.999).float()
        blur = [pool(m[None, None], 9, stride=1, padding=4)[0, 0] for m in (small[0] * weight, weight)]
        z = blur[0] / blur[1].clamp(min=1e-6)
        at = (torch.arange(n, device=DEVICE) + 0.5) * step
        x, y = (at[None, :] - K[0, 2]) / K[0, 0] * z, (at[:, None] - K[1, 2]) / K[1, 1] * z
        points = (torch.stack([x, y, z], dim=-1) - viewmat[:3, 3]) @ viewmat[:3, :3]
        across, along = torch.zeros_like(points), torch.zeros_like(points)
        across[:, 1:-1], along[1:-1] = points[:, 2:] - points[:, :-2], points[2:] - points[:-2]
        normals = torch.nn.functional.normalize(torch.linalg.cross(along, across), dim=-1)
        eye = -viewmat[:3, :3].T @ viewmat[:3, 3]
        front = (normals * torch.nn.functional.normalize(eye - points, dim=-1)).sum(-1)
        good = (blur[1] > 0.999) & (front > 0.3) & ((points - center).norm(dim=-1) < radius)
        good[[0, -1]] = good[:, [0, -1]] = False
        maps.append({"points": points, "normals": normals, "front": front, "good": good, "z": z, "color": color, "eye": eye,
                     "viewmat": viewmat, "K": K})

    def look(there, points):
        """The place of points in another photo's map, and how far behind the surface there they are."""
        seen = points @ there["viewmat"][:3, :3].T + there["viewmat"][:3, 3]
        n = len(there["z"])
        column, line = ((seen[:, k] / seen[:, 2] * there["K"][k, k] + there["K"][k, 2]) / step for k in (0, 1))
        inside = (column >= 0) & (column < n) & (line >= 0) & (line < n) & (seen[:, 2] > 0)
        column, line = (v.clamp(0, n - 1).long() for v in (column, line))
        return inside & there["good"][line, column], seen[:, 2] - there["z"][line, column]

    layers = []
    for i, here in enumerate(maps):
        points, normals, front = (here[k][here["good"]] for k in ("points", "normals", "front"))
        keep = torch.ones(len(points), dtype=torch.bool, device=DEVICE)
        for j, there in enumerate(maps):
            if j != i:
                covered, behind = look(there, points)
                its_front = (normals * torch.nn.functional.normalize(there["eye"] - points, dim=1)).sum(1)
                keep &= ~(covered & (behind.abs() < 0.01) & (its_front > front + (0.03 if j > i else -0.03)))
        points, normals = points[keep], normals[keep]
        width = (0.6 * step * here["z"][here["good"]][keep] / here["K"][0, 0]).log()
        layers.append({"means": points, "scales": torch.stack([width, width, width - 1], dim=1), "quats": facing(normals),
                       "opacities": torch.full_like(width, 2.2), "sh0": (here["color"][here["good"]][keep][:, None] - 0.5) / 0.28209479,
                       "shN": torch.zeros(len(points), *splat["shN"].shape[1:], device=DEVICE)})
    # The fog that these photos see just in front of the layer or in it goes behind it.
    splat, thick = {k: v.clone() for k, v in splat.items()}, splat["scales"].exp().max(dim=1).values
    move = torch.zeros_like(splat["means"])
    for there in maps:
        covered, behind = look(there, splat["means"])
        push = torch.where(covered & (behind.abs() < 0.03), (1.5 * thick - behind).clamp(min=0), 0.0)
        ahead = torch.nn.functional.normalize(splat["means"] - there["eye"], dim=1)
        move = torch.where((push > move.norm(dim=1))[:, None], push[:, None] * ahead, move)
    splat["means"] += move
    return {k: torch.cat([splat[k], *(layer[k] for layer in layers)]) for k in splat}


def keep_changes_near(before, after, center, radius):
    """The refitted splat inside a sphere and the original one outside it."""
    center = torch.tensor(center, device=DEVICE)
    inside = {k: (s["means"] - center).norm(dim=1) <= radius for k, s in (("before", before), ("after", after))}
    terms = max(s["shN"].shape[1] for s in (before, after))  # splats from two programs may differ in colour detail
    before, after = ({**s, "shN": torch.nn.functional.pad(s["shN"], (0, 0, 0, terms - s["shN"].shape[1]))} for s in (before, after))
    return {k: torch.cat([before[k][~inside["before"]], after[k][inside["after"]]]) for k in before}


def perceptual_loss():
    import lpips

    model = lpips.LPIPS(net="vgg", verbose=False).to(DEVICE).eval().requires_grad_(False)
    return lambda a, b: model(*(t.permute(2, 0, 1)[None] * 2 - 1 for t in (a, b))).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("pairs", nargs="+", metavar="ORBIT[=ENLARGED]")
    parser.add_argument("--steps", type=int, default=6000, help="more helps with many photos, such as 30000 for 120")
    parser.add_argument("--original-weight", type=float, default=1.0)
    parser.add_argument("--perceptual-weight", type=float, default=0.1,
                        help="keeps detail that differs slightly between frames from averaging into blur; 0 turns it off")
    parser.add_argument("--only-near", type=float, nargs=4, metavar=("X", "Y", "Z", "RADIUS"),
                        help="keep the input splat unchanged outside this sphere, for close-ups")
    parser.add_argument("--photos", help="set of real close-ups, e.g. DATA/closeup")
    parser.add_argument("--photo-count", type=int, help="use only the first N")
    parser.add_argument("--correct-cameras", action="store_true", help="fix small errors in the photos' cameras")
    parser.add_argument("--shape-rate", type=float, default=1.0,
                        help="below 1, change mostly colours; for one or two photos, which say little about shape")
    parser.add_argument("--camera-error", type=float, nargs=2, metavar=("DEGREES", "CM"),
                        help="move the photos' cameras on purpose, to test how much that hurts")
    parser.add_argument("--finer", type=float, metavar="PIXELS",
                        help="first cut the Gaussians until none is wider than this in any picture; brings out fine texture")
    parser.add_argument("--seed", type=int, default=0, help="another number takes the frames in another order")
    args = parser.parse_args()
    pairs = []
    for item in args.pairs:
        orbit, _, enlarged = item.partition("=")
        pairs.append(load_pair(orbit, enlarged or None))
    photos = load_photos(args.photos, args.photo_count) if args.photos else None
    if photos and args.camera_error:
        photos["viewmats"] = disturb(photos["viewmats"], *args.camera_error)
    perceptual = perceptual_loss() if args.perceptual_weight else None
    before = start = load_ply(args.input)
    if args.finer:
        views = [(v, p["high_K"], p["high_size"]) for p in pairs if p["high"] is not None for v in p["viewmats"]]
        views += [(v, K, photos["size"]) for v, K in zip(photos["viewmats"], photos["Ks"])] if photos else []
        sizes, directions = seen_by(before, views)
        start = cut_finer(before, args.finer * sizes, directions)
        print(f"Cut {len(before['means']):,} Gaussians into {len(start['means']):,}")
    splat = refine(start, pairs, args.steps, args.original_weight, perceptual, args.perceptual_weight,
                   photos=photos, correct_cameras=args.correct_cameras, shape_rate=args.shape_rate,
                   seed=args.seed)
    if args.only_near:
        splat = keep_changes_near(before, splat, args.only_near[:3], args.only_near[3])
    save_ply(args.output, splat)


if __name__ == "__main__":
    main()
