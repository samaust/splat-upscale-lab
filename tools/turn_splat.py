"""Turn a splat so that Z is up, which the other tools need, and optionally give it a real size.

    python tools/turn_splat.py input.ply output.ply --up y [--face-height 0.19]

--up is the axis that points up in the input: y, -y, x, -x, or z to change only the size. For y, a person who
looks along +Z in the input looks along -Y in the output. --face-height scales the splat until the face is that
high, in metres from chin to hairline: an average adult's is about 0.19. The colours that change with the
viewing direction are turned too.
"""
import argparse

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from splats import DEVICE, load_ply, save_ply

UP = {"x": (1, 0, 0), "-x": (-1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "z": (0, 0, 1)}


def turn_upwards(up):
    """The shortest rotation that brings the named axis to +Z."""
    up = np.array(UP[up], float)
    axis = np.cross(up, [0, 0, 1])
    return Rotation.from_rotvec(axis * np.pi / 2).as_matrix()


def turn_harmonics(rest, turn):
    """Spherical harmonics coefficients (N, K, 3), without the constant one, after a rotation."""
    if rest.shape[1] == 0:
        return rest
    from gsplat.cuda._torch_impl import _eval_sh_bases_fast

    count = rest.shape[1] + 1
    directions = torch.nn.functional.normalize(torch.randn(400, 3, generator=torch.Generator().manual_seed(0)), dim=1).double()
    turn = torch.tensor(turn, dtype=torch.float64)
    # The new colour seen along d is the old colour seen along R^-1 d. Solve for the coefficients that give this.
    new, old = _eval_sh_bases_fast(count, directions)[:, 1:], _eval_sh_bases_fast(count, directions @ turn)[:, 1:]
    matrix = torch.linalg.lstsq(new, old).solution.to(rest)
    return torch.einsum("jk,nkc->njc", matrix, rest)


def turn(splat, matrix, scale=1.0):
    """A splat rotated around the origin and scaled."""
    R = torch.tensor(matrix, dtype=torch.float32, device=splat["means"].device)
    aw, ax, ay, az = Rotation.from_matrix(matrix).as_quat()[[3, 0, 1, 2]].tolist()
    w, x, y, z = splat["quats"].unbind(1)
    quats = torch.stack([aw * w - ax * x - ay * y - az * z, aw * x + ax * w + ay * z - az * y,
                         aw * y - ax * z + ay * w + az * x, aw * z + ax * y - ay * x + az * w], 1)
    return {**splat, "means": splat["means"] @ R.T * scale, "scales": splat["scales"] + np.log(scale), "quats": quats,
            "shN": turn_harmonics(splat["shN"], matrix)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--up", choices=UP, required=True)
    parser.add_argument("--face-height", type=float, metavar="METRES")
    args = parser.parse_args(argv)
    splat = turn(load_ply(args.input), turn_upwards(args.up))
    if args.face_height:
        from locate_photos import FaceFinder, find_head

        height = find_head(splat, FaceFinder())[2]
        print(f"The face is {height:.4f} high, scaling by {args.face_height / height:.4f}")
        splat = turn(splat, np.eye(3), args.face_height / height)
    save_ply(args.output, splat)


if __name__ == "__main__":
    main()
