# A real person, from a 12-second video

2026-12-25, one A40, `experiments/real_person.sh`. The video is [A Man Wearing Shirt while Turning Around](https://www.pexels.com/video/a-man-wearing-shirt-while-turning-around-9558217/) by MART PRODUCTION on Pexels: a man turns once around himself in 4K, in front of a fixed camera. His pictures are not in this repository, only the scores.

1. One front frame became a frozen 360 degree orbit (MiniMax H3), and the orbit a splat of 206,512 Gaussians ([`methods/orbit_splat`](../../methods/orbit_splat)). The orbit closes, COLMAP placed all 73 frames, and the frames left out of the fit are predicted at 28.7 dB.
2. AnchorSplat upscaled it 20 times.
3. `tools/sharpen_face.py` sharpened the face with other frames of the video, used as ordinary photos.

## Scores

Measured on five frames that no version was made from, turned -33, -21, +1, +21 and +30 degrees. The face is about 280 pixels high in them.

| Splat | Likeness ↑ | Face PSNR ↑ | Face LPIPS ↓ |
| --- | ---: | ---: | ---: |
| `splat`: from the orbit | 0.833 | 21.0 | 0.266 |
| `anchorsplat` | 0.790 | 20.0 | 0.292 |
| `one_upscaled`: front photo and two AI side views | 0.856 | 20.2 | 0.232 |
| `three`: three photos, without AnchorSplat | 0.834 and 0.851 | 20.6 | 0.232 |
| `three_upscaled`: three photos | 0.899 | 21.9 | 0.189 |
| `three_corrected`: the same with `--correct-cameras` | 0.899 | 21.8 | 0.191 |
| `eight_upscaled`: eight photos | **0.936 and 0.926** | **22.5** | **0.154** |
| another real photo of him | 0.937 | | |

Two numbers are two runs. The last row compares each frame with the most similar of the three photos, so it is about the most that can be expected.

- **Later:** [all ways to use one photo, and EDGAR with three](real_person_one_photo.md).
- **It works on a real person.** The order is the same as with the computer-generated one: one photo with AI helps, three photos help more.
- **More frames help a lot.** With a video there is no reason to stop at three. The frames for scoring lie between the eight, the nearest 4 to 8 frames away, so this score says little about other angles.
- **AnchorSplat first, even though it lowers the score by itself.** Refitting the orbit splat directly gives streaks and double features. With eight photos the difference is small (0.920).
- **Beyond the photos nothing improves.** In profile, all versions are as blurry as before.

- **The back of the head can be damaged.** These scores only cover the face. Seen later: dark specks in the hair behind and a torn collar, because no photo shows them. [Fitting the whole video](turning_video.md) avoids that.

## Where the photos were taken from

The zoom was unknown. Estimated for each photo alone, it put the same camera 2.4 to 17.6 m away, and one photo was refused. `--same-zoom` looks for one zoom that suits all photos, and gave 2.79 to 2.87 m.

The front photo fits the splat to 0.2 % of the face's height, the sides to 1.6 and 2.7 %, about 5 mm. The orbit model saw only the front, so it invented the sides of the face, and not quite right. The script therefore accepts 3 %, and 5 % for eight photos.

## File size

`eight_upscaled` takes 617 MB, nearly all of it for the body, which AnchorSplat fills with almost invisible Gaussians. The sharpened head on the body of `splat` scores the same, in 81 MB.

## Limits

One man, with even light, a neutral face and little compression. He turned while the lights stood still, so the shading differs between photos. The likeness score comes from a face recognition model and depends on the photos chosen here; do not compare it with the scores of the computer-generated character.
