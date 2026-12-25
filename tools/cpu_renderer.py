"""Small, slow splat renderer in plain PyTorch, so the tools can be tested without a GPU.

It follows gsplat's `rasterization` for one pinhole camera and returns the same kind of result.
"""
import torch
from gsplat.cuda._torch_impl import _fully_fused_projection, _quat_scale_to_covar_preci, _spherical_harmonics


def rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, sh_degree=None, backgrounds=None):
    covars, _ = _quat_scale_to_covar_preci(quats, scales, True, False, triu=False)
    radii, means2d, depths, conics, _ = _fully_fused_projection(means, covars, viewmats, Ks, width, height)
    if sh_degree is None:
        rgb = colors
    else:
        eye = torch.linalg.inv(viewmats)[0, :3, 3]
        rgb = (_spherical_harmonics(sh_degree, means - eye, colors) + 0.5).clamp_min(0)

    ys, xs = torch.meshgrid(torch.arange(height) + 0.5, torch.arange(width) + 0.5, indexing="ij")
    pixels = torch.stack([xs, ys], dim=-1).reshape(-1, 1, 2)
    order = depths[0].argsort()
    order = order[(radii[0, order] > 0).all(dim=-1)]
    dx, dy = (pixels - means2d[0, order]).unbind(-1)
    a, b, c = conics[0, order].unbind(-1)
    alpha = opacities[order] * torch.exp(-0.5 * (a * dx**2 + c * dy**2) - b * dx * dy)
    through = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1]], dim=1), dim=1)
    weights = alpha * through
    coverage = weights.sum(1, keepdim=True)
    image = weights @ rgb[order] + (1 - coverage) * backgrounds
    info = {"means2d": means2d, "radii": radii, "width": width, "height": height, "n_cameras": 1, "gaussian_ids": None}
    return image.reshape(1, height, width, 3), coverage.reshape(1, height, width, 1), info
