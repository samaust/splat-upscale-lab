# splat-upscale-lab

Trying various techniques for upscaling 3D Gaussian splats, and comparing them on the same inputs.

| Method | Works from | Status |
| --- | --- | --- |
| [AnchorSplat](methods/anchorsplat) | the splat alone | Scripts ready, GPU run pending |
| [SuperGaussian](https://github.com/adobe-research/SuperGaussian) | the splat, through a video upscaler | Planned |
| [SplatSuRe](https://github.com/pranav-asthana/SplatSuRe) | the original photos | Planned |
| [SRGS](https://github.com/XiangFeng66/SRGS) | the original photos | Planned, as a baseline |

Each method has its own folder and its own environment, because their Python and PyTorch versions conflict. The scripts download the original projects at a pinned version instead of copying their code here. Each project keeps its own license.

## Test data

[Rocketbox](data/rocketbox): a computer-generated person rendered from known cameras, so results can be measured against the truth.

## Compare splats

```bash
pip install numpy plyfile
python tools/splat_stats.py before.ply after.ply
```

## Tests

```bash
pip install numpy plyfile pytest
pytest
```
