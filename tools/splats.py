"""Shared helpers: read and write 3DGS .ply files, load a rendered test set, and draw splats."""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

# SPLAT_CPU=1 uses the slow renderer in cpu_renderer.py, for tests on machines without a GPU.
CPU = os.environ.get("SPLAT_CPU") == "1"
DEVICE = "cpu" if CPU else "cuda"


def load_ply(path, device=DEVICE):
    """Parameters as stored in the file: log scales, logit opacities, SH coefficients (N, K, 3)."""
    vertex = PlyData.read(str(path))["vertex"]
    names = {p.name for p in vertex.properties}

    def stack(columns):
        return torch.tensor(np.stack([vertex[c] for c in columns], axis=1).astype(np.float32), device=device)

    count = len(vertex["x"])
    rest = sum(n.startswith("f_rest_") for n in names)
    splat = {
        "means": stack("xyz"),
        "scales": stack([f"scale_{i}" for i in range(3)]),
        "quats": stack([f"rot_{i}" for i in range(4)]),
        "opacities": stack(["opacity"])[:, 0],
        "sh0": stack([f"f_dc_{i}" for i in range(3)])[:, None, :],
        "shN": torch.zeros(count, 0, 3, device=device),
    }
    if rest:  # stored colour by colour
        flat = stack([f"f_rest_{i}" for i in range(rest)])
        splat["shN"] = flat.reshape(count, 3, rest // 3).transpose(1, 2).contiguous()
    return splat


def save_ply(path, splat):
    s = {k: v.detach().cpu().float() for k, v in splat.items()}
    count, rest = len(s["means"]), s["shN"].shape[1] * 3
    columns = torch.cat(
        [
            s["means"],
            torch.zeros(count, 3),
            s["sh0"].reshape(count, 3),
            s["shN"].transpose(1, 2).reshape(count, rest),
            s["opacities"].reshape(count, 1),
            s["scales"],
            s["quats"],
        ],
        dim=1,
    ).numpy()
    names = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
    names += [f"f_rest_{i}" for i in range(rest)] + ["opacity"]
    names += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    data = np.empty(count, dtype=[(n, "f4") for n in names])
    for i, name in enumerate(names):
        data[name] = columns[:, i]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(data, "vertex")]).write(str(path))


def load_views(folder, name, size=None, device=DEVICE):
    """Images (premultiplied RGB and alpha), world-to-camera matrices and intrinsics of one set."""
    folder = Path(folder)
    info = json.loads((folder / f"transforms_{name}.json").read_text())
    full = info["w"]
    size = size or full
    if full % size:
        raise ValueError(f"{full} px images cannot be reduced evenly to {size} px")
    factor = full // size
    colors, alphas, viewmats, Ks, knowns = [], [], [], [], []

    def intrinsics(fov):
        focal = size / 2 / math.tan(fov / 2)
        return torch.tensor([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]], dtype=torch.float32, device=device)

    for frame in info["frames"]:
        rgba = np.asarray(Image.open(folder / frame["file_path"]).convert("RGBA"), dtype=np.float32) / 255
        rgba = torch.tensor(np.concatenate([rgba[..., :3] * rgba[..., 3:], rgba[..., 3:]], axis=-1))
        if factor > 1:  # average each block, in premultiplied form so edges stay clean
            rgba = rgba.reshape(size, factor, size, factor, 4).mean(dim=(1, 3))
        if "known_path" in frame:  # which part the camera saw at all
            seen = np.asarray(Image.open(folder / frame["known_path"]).convert("L"), dtype=np.float32) > 127
            knowns.append(torch.tensor(seen.reshape(size, factor, size, factor).all(axis=(1, 3))[..., None]))
        colors.append(rgba[..., :3])
        alphas.append(rgba[..., 3:])
        c2w = np.array(frame["transform_matrix"]) @ np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL to OpenCV
        viewmats.append(np.linalg.inv(c2w))
        Ks.append(intrinsics(frame.get("camera_angle_x", info["camera_angle_x"])))  # photos may differ in zoom
    return {
        "color": torch.stack(colors).to(device),
        "alpha": torch.stack(alphas).to(device),
        "viewmats": torch.tensor(np.stack(viewmats), dtype=torch.float32, device=device),
        "K": intrinsics(info["camera_angle_x"]),
        "Ks": torch.stack(Ks),
        "size": size,
        "fov": info["camera_angle_x"],
        **({"known": torch.stack(knowns).to(device)} if knowns else {}),
    }


def rasterize(means, quats, scales, opacities, colors, viewmat, K, width, height, background, sh_degree=None):
    """Draw Gaussians. Without a degree, `colors` holds one RGB value for each."""
    if CPU:
        from cpu_renderer import rasterization

        kwargs = {}
    else:
        from gsplat import rasterization

        kwargs = {"packed": False}
    image, alpha, info = rasterization(means, quats, scales, opacities, colors, viewmat[None], K[None], width, height,
                                       sh_degree=sh_degree, backgrounds=background[None], **kwargs)
    return image[0], alpha[0], info


def render(splat, viewmat, K, size, background, sh_degree=None):
    """Draw one view. Returns the image (H, W, 3), the alpha (H, W, 1) and gsplat's info."""
    colors = torch.cat([splat["sh0"], splat["shN"]], dim=1)
    if sh_degree is None:
        sh_degree = int(round(colors.shape[1] ** 0.5)) - 1
    return rasterize(splat["means"], splat["quats"] / splat["quats"].norm(dim=-1, keepdim=True), splat["scales"].exp(),
                     torch.sigmoid(splat["opacities"]), colors, viewmat, K, size, size, background, sh_degree)


def ssim(a, b, window=11):
    """Mean structural similarity of two (H, W, 3) images."""
    x = torch.arange(window, dtype=a.dtype, device=a.device) - window // 2
    g = torch.exp(-(x**2) / (2 * 1.5**2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
    kernel = g.expand(3, 1, window, window)
    a, b = (t.permute(2, 0, 1)[None] for t in (a, b))

    def blur(t):
        return torch.nn.functional.conv2d(t, kernel, groups=3, padding=window // 2)

    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a**2, blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return score.mean()
