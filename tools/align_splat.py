"""Turn, shift and scale a splat until it looks like pictures with known cameras.

    python tools/align_splat.py IN.ply DATA OUT.ply [--set references] [--colours]

The splat must be upright and look along -Y already, as find_cameras.py makes it, but its size and place may be off.
"""
import argparse

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from splats import DEVICE, load_ply, load_views, render, save_ply
from turn_splat import turn
from turning import blurred

NUDGE = (0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01)  # radians, metres, and the logarithm of the scale


def through(change, viewmat):
    """What a camera sees of a changed splat, as another camera on the unchanged one. The size drops out."""
    rotation = torch.tensor(Rotation.from_rotvec(change[:3]).as_matrix(), dtype=torch.float32, device=DEVICE)
    shift = torch.tensor(change[3:6], dtype=torch.float32, device=DEVICE)
    out = viewmat.clone()
    out[:3, :3] = viewmat[:3, :3] @ rotation
    out[:3, 3] = (viewmat[:3, :3] @ shift + viewmat[:3, 3]) / float(np.exp(change[6]))
    return out


def looked_at(viewmats):
    """The point that is nearest to the middle of all pictures."""
    c2w = torch.linalg.inv(viewmats)
    origins, axes = c2w[:, :3, 3], c2w[:, :3, 2]
    across = torch.eye(3, device=viewmats.device)[None] - axes[:, :, None] * axes[:, None, :]
    return torch.linalg.solve(across.sum(0), (across @ origins[:, :, None]).sum(0))[:, 0]


@torch.no_grad()
def find_change(splat, views, steps=20, blurs=(0.06, 0.02, 0)):
    """Turn, shift and logarithm of the scale, from comparing with all pictures (Gauss-Newton with damping)."""
    black = torch.zeros(3, device=DEVICE)
    change = np.concatenate([np.zeros(3), looked_at(views["viewmats"]).cpu().numpy(), [0.0]])
    wanted = torch.cat([views["color"], views["alpha"]], -1)

    def seen(change, width):
        parts = []
        for viewmat, K in zip(views["viewmats"], views["Ks"]):
            picture, alpha, _ = render(splat, through(change, viewmat), K, views["size"], black)
            parts.append(blurred(torch.cat([picture, alpha], -1), width).ravel())
        return torch.cat(parts)

    for blur in blurs:
        width = round(blur * views["size"])
        target = torch.cat([blurred(picture, width).ravel() for picture in wanted])
        off = seen(change, width) - target
        now, damping = off.abs().sum(), 1e-2
        for _ in range(steps):
            effect = torch.stack([(seen(change + np.eye(7)[k] * NUDGE[k], width) - target - off) / NUDGE[k] for k in range(7)], 1)
            weight = 1 / (off.abs() + 0.02)
            normal, slope = effect.T @ (effect * weight[:, None]), effect.T @ (off * weight)
            better = False
            for _ in range(5):
                step = torch.linalg.solve(normal + damping * torch.diag(normal.diag()), slope).cpu().numpy()
                tried_off = seen(change - step, width) - target
                if (then := tried_off.abs().sum()) < now:
                    better = now - then > 1e-4 * now
                    change, off, now, damping = change - step, tried_off, then, max(damping / 5, 1e-5)
                    break
                damping *= 5
            if not better:
                break
    return change, (now / wanted[..., 3].sum()).item()


def apply(splat, change):
    out = turn(splat, Rotation.from_rotvec(change[:3]).as_matrix(), float(np.exp(change[6])))
    return {**out, "means": out["means"] + torch.tensor(change[3:6], dtype=torch.float32, device=out["means"].device)}


@torch.no_grad()
def match_colours(splat, views):
    """The splat with the brightness and contrast of red, green and blue that the pictures have, and both factors."""
    ours, theirs = [], []
    for viewmat, K, color, alpha in zip(views["viewmats"], views["Ks"], views["color"], views["alpha"]):
        picture, solid, _ = render(splat, viewmat, K, views["size"], torch.zeros(3, device=DEVICE))
        both = (solid[..., 0] > 0.98) & (alpha[..., 0] > 0.98)
        ours.append(picture[both])
        theirs.append(color[both])
    ours, theirs = torch.cat(ours), torch.cat(theirs)
    gain = theirs.std(0) / ours.std(0)
    offset = theirs.mean(0) - gain * ours.mean(0)
    # colour = 0.5 + C0 * sh0 + the rest
    plain = gain * splat["sh0"] + (0.5 * gain + offset - 0.5) / 0.28209479177387814
    return {**splat, "sh0": plain, "shN": splat["shN"] * gain}, gain, offset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("data")
    parser.add_argument("output")
    parser.add_argument("--set", default="references")
    parser.add_argument("--size", type=int, default=512, help="compare pictures of this many pixels")
    parser.add_argument("--colours", action="store_true", help="also give it the colours of the pictures")
    args = parser.parse_args(argv)
    splat, views = load_ply(args.input), load_views(args.data, args.set, args.size)
    change, error = find_change(splat, views)
    print(f"Turned {np.degrees(np.linalg.norm(change[:3])):.1f} degrees, shifted {np.round(100 * change[3:6], 1).tolist()} cm, "
          f"scaled by {np.exp(change[6]):.3f}, mismatch {error:.3f}")
    splat = apply(splat, change)
    if args.colours:
        splat, gain, offset = match_colours(splat, views)
        print(f"Red, green and blue times {[round(v, 3) for v in gain.tolist()]}, plus {[round(v, 3) for v in offset.tolist()]}")
    save_ply(args.output, splat)


if __name__ == "__main__":
    main()
