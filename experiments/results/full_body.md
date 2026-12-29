# A whole person, from head to toe

2026-12-28, one A40, `experiments/real_person_orbits.sh` with `LOWEST=-60`. The [first real person](real_person_orbits.md) was cut off at the hips, so the view from below was useless. This one is visible down to the shoes: `male-3-outdoor` of the [People-Snapshot dataset](https://graphics.tu-bs.de/people-snapshot), in a park, at 1080 x 1080 pixels.

T. Alldieck, M. Magnor, W. Xu, C. Theobalt and G. Pons-Moll. *Video Based Reconstruction of 3D People Models*. CVPR 2018. The dataset is only for non-commercial research, education and art, and may not be passed on. That is why there are no pictures here, and the splat is not published either.

1. The first of his three turns, 268 frames, loses its background with [`remove_background.py`](../../methods/orbit_splat/remove_background.py).
2. From there on everything is as for the first person. All five AI clips were right on the first try, and COLMAP placed 284 of the 310 frames.

```bash
LOWEST=-60 VERSIONS=none KEEP="30 60 85 110 130 150 175 200 225 245" \
  experiments/real_person_orbits.sh man.mp4 full-body "young man with short dark hair and a beard, a red t-shirt ..."
```

## Scores

On the ten frames that no fit has used:

| Splat | Likeness ↑ | PSNR front ↑ | Side | Back | LPIPS front ↓ | Side | Back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `video`: without the clips | 0.924 | 30.8 | 27.2 | 26.7 | 0.022 | 0.039 | 0.034 |
| `clips`: the AI clips alone | 0.717 | 27.4 | 25.4 | 24.8 | 0.055 | 0.067 | 0.064 |
| `clips_video`, two runs | 0.912, 0.908 | 30.8, 30.9 | 29.4, 28.8 | 28.6, 28.5 | 0.020, 0.019 | 0.040, 0.037 | 0.032, 0.035 |

The scores compare whole frames on a plain background, and he is smaller in them. Do not compare them with those of the first person.

- **At eye level it is as good, and nearer to the real frames from the side and behind**, by about 2 dB. The likeness is slightly lower. With one run of `video` that may be chance.
- **From above it is much better**, judged by eye: no streaks on the shoulders and in the hair, whole hands, and the print on the shirt stays readable.
- **From below it now works too**, because H3 has seen his shoes: straight legs and real soles. The video alone leaves torn shoes and a white blot on the shirt.
- **The face from below is no better than with the video alone.** Its nose is slightly doubled. A first run, which only protected the whole body from below and not the head, even left a dark smudge on the chin.
- **Small steps are not a big problem.** He turns by stepping, so his legs and arms are a little different in each frame. The trousers lose some of their folds, no more.

## Removing the background

The dataset comes with outlines. Those that BiRefNet finds were slightly better: the others had some grass at a shoe. Both leave a thin bright line in front of a bright wall, which is gone after taking one pixel off all around. That is the default now.

## Limits

One man and one set of clips. His face is only 90 pixels high in the video, against 280 for the first person, and it is softer. [Enlarging the heads first](sharper_face.md) helps a little. The top, the soles and everything else that the video does not show are guesses. The whole way took 1 hour 35 minutes on an A40, after 6 minutes of installing.
