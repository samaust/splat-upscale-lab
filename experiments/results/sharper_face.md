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
