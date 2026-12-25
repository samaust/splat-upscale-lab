# splat-upscale-lab

Trying various techniques for upscaling 3D Gaussian splats, and comparing them on the same inputs.

| Method | Works from | Status |
| --- | --- | --- |
| [AnchorSplat](methods/anchorsplat) | the splat alone | Works, published scores reproduced |
| [Video upscaling](methods/video_upscale), the SuperGaussian recipe with SeedVR2 | the splat alone | Works: sharper face, weaker likeness |
| [Real close-ups](experiments/rocketbox_closeups.sh): refit to a few sharp photos of the face | the splat and 1 to 8 photos | Works best: sharp and faithful from 3 photos |
| [AI-sharpened side views](methods/side_views): replaces missing close-ups | the splat and 1 photo | Works: clean from every side, slightly younger face |
| [SplatSuRe](https://github.com/pranav-asthana/SplatSuRe) | the original photos | Planned |
| [SRGS](https://github.com/XiangFeng66/SRGS) | the original photos | Planned, as a baseline |

Results on a low-resolution splat of a person: [AnchorSplat](experiments/results/rocketbox.md), [video upscaling](experiments/results/rocketbox_video.md), [real close-ups](experiments/results/rocketbox_closeups.md), [one photo with AI side views](experiments/results/rocketbox_single_photo.md).

Each method has its own folder and its own environment, because their Python and PyTorch versions conflict. The scripts download the original projects at a pinned version instead of copying their code here. Each project keeps its own license.

## Test data

[Rocketbox](data/rocketbox): a computer-generated person rendered from known cameras, so results can be measured against the truth.

## Run the experiment

On a Linux machine with an NVIDIA GPU, the CUDA 11.8 toolkit and [uv](https://docs.astral.sh/uv/):

```bash
tools/setup.sh
methods/anchorsplat/setup.sh
experiments/rocketbox.sh Male_Adult_13
```

This takes about 15 minutes after the installs, on an RTX A5000.

## Tools

| Script | Use |
| --- | --- |
| `tools/splat_stats.py` | Gaussian count, size and opacity of one or more `.ply` files (no GPU needed) |
| `tools/fit_splat.py` | Fit a splat to rendered views, at full or reduced resolution |
| `tools/compare_splats.py` | Score splats against true renders, with side-by-side pictures |
| `tools/turntable.py` | Side-by-side turntable video |
| `tools/adjust_splat.py` | Fill gaps or remove faint Gaussians, without AI |
| `tools/orbit_frames.py` | Film a splat from circling cameras |
| `tools/refine_splat.py` | Refit a splat to enlarged frames of itself, or to real close-ups |
| `tools/side_views.py` | Draw a splat from beside a photo's camera |
| `tools/pick_views.py` | Clean up AI-sharpened views and keep the most faithful ones |
| `tools/likeness.py` | Score how much a person still looks like themselves |

## Tests

```bash
pip install numpy plyfile pytest
pytest
```

With `torch` and `gsplat` installed, this also fits and scores a tiny splat on the CPU, in about a minute.
