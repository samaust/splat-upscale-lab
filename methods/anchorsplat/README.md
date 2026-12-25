# AnchorSplat

Upscales an existing 3DGS `.ply` directly in 3D, in one network pass. The original photos are not needed.

- Paper: [arXiv:2607.01290](https://arxiv.org/abs/2607.01290) (ECCV 2026)
- Code: [zhude233/AnchorSplat](https://github.com/zhude233/AnchorSplat), MIT license, pinned to `7a15ce6`

## Run it

Needs Linux, an NVIDIA RTX 30 series GPU or newer, the CUDA 11.8 toolkit and [uv](https://docs.astral.sh/uv/).

```bash
methods/anchorsplat/setup.sh                             # once: source, environment, weights
methods/anchorsplat/upscale.sh input.ply output.ply      # 20 Gaussians for each input Gaussian
methods/anchorsplat/upscale.sh input.ply output.ply 1x   # refine only, same Gaussian count
methods/anchorsplat/benchmark.sh                         # compare with the published scores (3.4 GB download)
```

`setup.sh` puts everything in `work/anchorsplat`, which git ignores.

## Status

Installed and run on an RTX A5000 with CUDA 11.8 on 2026-12-24. The published 20x scores on the 30-object test set are reproduced (1x was not run to the end):

| Splat | PSNR (published) | SSIM (published) | LPIPS (published) |
| --- | --- | --- | --- |
| input | 31.04 (31.04) | 0.917 (0.917) | 0.076 (0.077) |
| 20x | 36.51 (36.51) | 0.944 (0.944) | 0.055 (0.055) |

Their evaluation trims each result to the true outline before scoring, which hides blurry edges. Our [Rocketbox experiment](../../experiments/results/rocketbox.md) does not.

## Differences from the upstream instructions

- **FlashAttention is installed.** The default model requires it, but the upstream `environment.yml` leaves it out.
- **`pointops` and `pointgroup_ops` are stubbed** (`stubs/`). Pointcept imports these compiled libraries for other models, so the import fails without them. AnchorSplat never calls them, and the stubs raise an error if anything does.

## Things to watch

- The 20x model multiplies the file size too. A scene with 1 million Gaussians would become 20 million, so use `1x` or set `MAX_INPUT_GAUSSIANS` for large scenes. That limit drops Gaussians at random, which leaves gaps.
- Most of the 20x Gaussians are nearly invisible (62% on the demo, 72% on Rocketbox), but removing them still lowers quality.
- It was trained on single synthetic objects. Full scenes are outside what the paper measures.

## Test without a GPU

`cpu_test/run_untrained.py` runs the whole pipeline with random weights. It checks the code path, not quality.
It needs the CPU `spconv` package, and `PYTHONPATH` must include `stubs`, `cpu_test`, and the AnchorSplat and Pointcept source folders.
