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

Always enlarge the heads (`PLAIN=1`), it costs 10 minutes. Trust the version with AI if the video is clean, and compare the two if it is not. One person was tested each way, and each version was fitted once. Three runs of the full way gave this man a likeness of 0.912, 0.908 and 0.942 (without `--finer 4`), so a difference of 0.03 can be chance.

One version takes about 11 minutes on an A40, plus 5 for the upscaler.
