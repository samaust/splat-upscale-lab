# SplatSuRe

[SplatSuRe](https://github.com/pranav-asthana/SplatSuRe) (Asthana et al., CVPR 2026, [arXiv 2512.02172](https://arxiv.org/abs/2512.02172)) makes a sharper splat from small photos and versions of them that an AI has enlarged. It uses the enlarged ones only where that is needed. If one photo shows the face from nearby, that photo has the true detail, and the AI's guess in the other photos is left out.

1. Fit a splat to the small photos.
2. For each Gaussian, compare how large it is in the photo that shows it largest and in the one that shows it smallest. If they differ enough, a nearer photo has seen it.
3. Fit a new splat, to the small photos everywhere, and to the enlarged ones where no nearer photo exists.

It needs the original photos and their cameras, taken from different distances. It does not improve a splat that you already have.

## Run it

```bash
tools/setup.sh
methods/srgs/setup.sh       # for SwinIR, which enlarges the photos
methods/splatsure/setup.sh

source work/tools-venv/bin/activate
python tools/photo_set.py make DATA photos --set mixed --size 256
work/srgs/venv/bin/python methods/srgs/enlarge.py photos enlarged
python tools/photo_set.py add photos enlarged swinir
methods/splatsure/train.sh photos swinir output.ply
```

`USE=all` and `USE=none` use the enlarged photos everywhere or nowhere, to see what the choice adds. `experiments/rocketbox_photos.sh` compares everything on a Rocketbox character, also with [SeedVR2](../video_upscale) as the upscaler.

## Status

Installed and run on an RTX A5000 with CUDA 11.8 on 2026-12-29. On [120 small photos of a Rocketbox man](../../experiments/results/rocketbox_photos.md) it is the best of the AI methods. But without the enlarged photos (`USE=none`) it is almost as good, so most of the gain is not from AI.

## Things to watch

- The authors enlarge with StableSR. Any upscaler works; SwinIR is careful and SeedVR2 bolder.
- The threshold for "nearer" is 1.1, as in the authors' script. The program's own default is 1.7. Around one person almost everything passes 1.1, so the AI is hardly used. In the test, 1.7 gave the same result.
- Compiling needs a lot of memory. If the compiler is killed, close other jobs or set `MAX_JOBS=2`, and run the setup again.
- It trains on a white background, so faint white Gaussians around a person can go unnoticed. They show on another background.

## Licence

**Only for non-commercial research and evaluation**: the 3DGS licence of Inria and MPII, for SplatSuRe and its renderer. fused-ssim is MIT. Nothing of it is copied here; `setup.sh` downloads fixed versions.
