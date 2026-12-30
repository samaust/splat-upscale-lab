# A sharper face for a small video

In a video that shows someone from head to toe, the face has few pixels: 90 in height for [this man](full_body.md). Can an AI upscaler add the missing detail, and is it the true detail?

`experiments/sharper_face.sh` repeats the last fit to the video, but with enlarged pictures of the head: [`tools/sharp_heads.py`](../../tools/sharp_heads.py) cuts out the head in each frame, [SeedVR2 3B](../../methods/video_upscale) enlarges it to 1024 x 1024 pixels, and what comes out is corrected until it looks like the video again when it is reduced. The rest of the body and the positions still come from the video itself.

## Against a 4K original

2026-12-29, one A40, `PLAIN=1 experiments/sharper_face_check.sh` with [the video of the first real person](real_person.md). Shrunk to a third, 1364 x 720 pixels, his face is about 90 pixels high too. All splats are made from the small video. They are scored on eleven frames of the **4K original**, which none of them has seen. The upscaler has not seen these moments in the small video either.

| Splat | Likeness ↑ | PSNR front ↑ | Side | Back | LPIPS front ↓ | Side | Back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `video`: the small video | 0.942 | 29.0 | 29.8 | 28.1 | 0.081 | 0.083 | 0.098 |
| `video_plain`: heads enlarged without AI | 0.959 | **30.3** | **30.7** | **28.3** | 0.082 | 0.088 | 0.106 |
| `video_sharp`: heads enlarged with AI | **0.961** | 30.0 | 30.6 | 28.0 | **0.054** | **0.057** | **0.078** |
| For comparison: [made from the 4K video](real_person_orbits.md), two runs | 0.951, 0.945 | 29.7, 29.5 | 30.4, 30.2 | 29.7, 30.0 | 0.056, 0.052 | 0.060, 0.057 | 0.064, 0.058 |

- **The AI brings back detail that is really there.** LPIPS falls by a third in front and at the sides, down to what the 4K video itself gives. Behind, where he only has curls, it falls by a fifth.
- **The face stays his.** The likeness goes up, not down.
- **Part of the gain needs no AI.** Fitting to enlarged pictures instead of small ones already gives the better likeness and PSNR: the splat is drawn finer than the video, and many frames together know more than one. But it stays blurry.
- By PSNR, no AI is slightly better. That is usual: a blurry guess is never far off, and a sharp curl in the wrong place counts twice.
- Shrinking a clean 4K video is kinder than a real small video, with its noise and compression.

## Without AI: drawing the splat finer

2026-12-29, one A40, `PLAIN=1 FINER=4 experiments/sharper_face_check.sh`. `tools/fit_video.py --finer 4` draws the splat finer than the video while fitting, 4 times for the head and 3 times for the body, and averages it to compare. This [worked very well on made-up photos](rocketbox_photos.md). Here it is on real footage. All six splats are new, from the same small video, and are scored against the 4K original as above.

The head:

| Splat | AI | Likeness ↑ | PSNR front ↑ | Side | Back | LPIPS front ↓ | Side | Back |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `video` | no | 0.953 | 28.7 | 29.4 | 28.0 | 0.079 | 0.085 | 0.098 |
| `video_plain` | no | 0.955 | 30.2 | 30.1 | 28.3 | 0.088 | 0.089 | 0.104 |
| `video_sharp` | heads | 0.955 | 29.9 | 29.9 | 28.0 | **0.056** | **0.061** | 0.078 |
| `video_finer`: drawn finer | no | 0.967 | 30.8 | **30.8** | **29.0** | 0.073 | 0.084 | 0.095 |
| `video_finer_exact`: the same with `--perceptual-weight 0` | no | **0.976** | **31.0** | 30.1 | 28.8 | 0.089 | 0.107 | 0.111 |
| `video_finer_sharp`: drawn finer, with enlarged heads | heads | 0.961 | 29.8 | 29.3 | 27.6 | **0.056** | 0.063 | **0.077** |

The whole person:

| Splat | PSNR front ↑ | Side | Back | LPIPS front ↓ | Side | Back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `video` | 25.2 | 26.6 | 25.2 | 0.099 | 0.073 | 0.112 |
| `video_plain` | 25.1 | **26.7** | 25.2 | 0.098 | 0.073 | 0.113 |
| `video_sharp` | 25.1 | 26.5 | 25.1 | 0.095 | 0.072 | 0.111 |
| `video_finer` | 25.5 | 26.4 | 25.3 | **0.090** | 0.075 | 0.108 |
| `video_finer_exact` | **26.2** | 26.2 | **25.7** | 0.102 | 0.091 | 0.118 |
| `video_finer_sharp` | 25.4 | 26.3 | 25.2 | **0.090** | **0.071** | **0.105** |

- **Drawing finer brings out true detail without AI.** The head gains 1 to 2 dB on every side, and the likeness goes up. It beats enlarging the heads without AI in every score.
- **The AI heads still look sharper**, by a quarter in front and at the sides, and by a sixth behind. But they are less exact, by about 1 dB.
- **Both together** are no better than the AI alone on the head. They are the sharpest on the whole person, by a little.
- **The gain is much smaller than on made-up photos**, where it was 6 to 9 dB. That man stood still and the cameras were exact.
- **The body hardly gains.** His sleeves, hands and hem are blurred in every version: the arms move while he turns, and the fit treats the body as rigid. More pixels cannot repair that.
- Without the perceptual part, the head is closest in likeness and front PSNR, but it looks softer.
- Close up, `video_finer` has faint fine stripes on the chin.

`video_finer` was fitted twice. The two differ by at most 0.1 dB, 0.001 in LPIPS and 0.001 in likeness. Both began from the same first splat, so a new start could differ more.

Drawing finer takes about 15 to 20 minutes on an A40 instead of 12.

## The man who is visible from head to toe

2026-12-29, the same A40. `LOWEST=-60 PLAIN=1 experiments/sharper_face.sh` after the [full way with five AI clips](full_body.md) for a man from People-Snapshot (Alldieck et al., *Video Based Reconstruction of 3D People Models*, CVPR 2018, only for non-commercial use, so without pictures here). There is no larger original of this video. The scores are against ten frames of the video itself, which cannot reward new detail. They only show whether the face drifts away.

| Splat | Likeness ↑ | PSNR front ↑ | Side | Back | LPIPS front ↓ | Side | Back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clips_video`: as before | 0.934 | 30.5 | 29.5 | 29.5 | 0.021 | 0.030 | 0.029 |
| `clips_video_plain`: heads enlarged without AI | 0.930 | 29.9 | 30.0 | 29.2 | 0.030 | 0.034 | 0.039 |
| `clips_video_sharp`: heads enlarged with AI | 0.907 | 29.0 | 29.5 | 28.8 | 0.048 | 0.049 | 0.059 |

- **Both are cleaner by eye**, also from above and below: no more stray hairs around the head, one nose instead of nearly two from below, a cleaner mouth and ear. The body is unchanged.
- **AI adds little here**: a sharper outline and beard stubble. The eyes stay soft. The likeness is 0.027 lower, which may be chance, and nobody can check whether the new detail is his. This video is softer than a clean 4K one that was shrunk, so there is less for the upscaler to hold on to.
- **Without AI is the safer choice for him**, and with AI the one that looks a little sharper.

These scores need `--finer 4`: the splat is drawn 4 x 4 times finer and averaged. Drawn straight at the size of the video, thin Gaussians get hard edges, and the likeness of the last row was only 0.890.

## In short

Use `--finer 4` for a small video (`FINER=4`): it is the most exact and needs no AI. If it must look as sharp as possible, use the enlarged heads as well (`video_finer_sharp`). Trust the AI if the video is clean, and compare the two if it is not. One person was tested each way, and most versions were fitted once. Three runs of the full way gave this man a likeness of 0.912, 0.908 and 0.942 (without `--finer 4`), so a difference of 0.03 can be chance.

One version takes about 11 minutes on an A40, plus 5 for the upscaler.
