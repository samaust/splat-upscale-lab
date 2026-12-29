# SRGS

[SRGS](https://github.com/XiangFeng66/SRGS) (Feng et al., [arXiv 2404.10318](https://arxiv.org/abs/2404.10318), 2024) makes a sharper splat from small photos: enlarge every photo 4 times with [SwinIR](https://arxiv.org/abs/2108.10257), and fit a new splat to them. It is here as the simplest method of its kind, to compare others with.

It needs the original photos and their cameras, and starts from nothing. It does not improve a splat that you already have.

## Run it

```bash
tools/setup.sh
methods/srgs/setup.sh

source work/tools-venv/bin/activate
python tools/photo_set.py make DATA photos --set mixed --size 256
methods/srgs/train.sh photos output.ply
```

`methods/srgs/enlarge.py photos OUT_DIR` only enlarges the photos, for use with other methods. `experiments/rocketbox_photos.sh` compares everything on a Rocketbox character.

## Status

Installed and run on an RTX A5000 with CUDA 11.8 on 2026-12-29. On [120 small photos of a Rocketbox man](../../experiments/results/rocketbox_photos.md) it is good on the face. On the body it is no better than a fit without any AI.

## Things to watch

- **The published code is not the whole paper.** The paper also checks the splat against the original small photos. In the code that part is switched off, so the enlarged photos are trusted completely. It is run as published here. `tools/fit_splat.py --enlarged` does check both, and stands next to it in the experiment.
- **SwinIR draws dark lines around the subject if the photos were not reduced with bicubic interpolation.** `tools/photo_set.py` does that.
- It trains on a white background, so faint white Gaussians around a person can go unnoticed. They show on another background.
- Its reader for Blender-style data is broken, so `tools/photo_set.py` writes COLMAP files.

## Licences

**Only for non-commercial research.** Nothing of it is copied here; `setup.sh` downloads fixed versions.

| Part | Licence |
| --- | --- |
| SRGS | **no licence file**, which means all rights reserved. It is made from the 3DGS code below |
| [3DGS renderer](https://github.com/graphdeco-inria/diff-gaussian-rasterization) and [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn) | Inria and MPII, non-commercial research and evaluation |
| SwinIR, model and weights | Apache 2.0, from [the original](https://github.com/JingyunLiang/SwinIR) |
