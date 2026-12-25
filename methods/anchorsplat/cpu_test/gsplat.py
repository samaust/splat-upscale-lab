"""Import-only stand-in for gsplat, which needs CUDA. Upscaling a .ply never renders."""


def rasterization(*args, **kwargs):
    raise RuntimeError("Rendering needs the real gsplat and a GPU")
