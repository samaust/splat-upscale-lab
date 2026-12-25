# Filming a turning person with a rising camera

2026-12-25, one A40. A splat fitted to a [video from one height](turning_video.md) looks wrong from above, and a [test with many cameras](camera_heights.md) showed that more heights fix that. Here one moving camera does the same: `tools/fit_video.py --moving-camera` finds out for each frame how far the person has turned, and how much higher and nearer the camera is.

`experiments/rocketbox_rising.sh`: Male_Adult_13 turns twice in 20 seconds, in two made-up videos of 100 frames each. In `level` the camera is fixed. In `rising` it is held in a hand: it goes up by 55 degrees, comes 75 cm nearer, and shakes. 88 frames are for the fit. Both start from the same splat, `low`, which was fitted to 256-pixel pictures.

## How well the movements were found

| | `level`, mean | Worst | `rising`, mean | Worst |
| --- | ---: | ---: | ---: | ---: |
| Turn of the body | 0.8° | 2.1° | 0.2° | 0.7° |
| Turn of the head | 0.7° | 2.6° | 0.5° | 1.7° |
| Height of the camera | 0.9° | 2.1° | 0.7° | 1.7° |
| Place of the body | 17 mm | 40 mm | 16 mm | 45 mm |

The fixed camera has a height too, because a lean of the body looks the same as a higher camera.

## The splats

Scores of the head on 32 pictures that belong to neither video, from all sides and 0, 20, 40 and 60 degrees above the first camera. "Above" is 40 and 60 degrees, from all sides.

| Splat | Likeness ↑ | PSNR front ↑ | Side | Back | Above | LPIPS front ↓ | Side | Back | Above |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `low`: start | 0.586 | 24.1 | 23.9 | 23.9 | 23.3 | 0.157 | 0.197 | 0.196 | 0.206 |
| `level`: fixed camera | 0.940 | 32.4 | 29.3 | 29.0 | 22.6 | 0.026 | 0.039 | **0.041** | 0.122 |
| `rising`: rising camera | **0.990** | **34.5** | **31.3** | **32.0** | **28.2** | **0.019** | **0.032** | 0.044 | **0.046** |

![True render, start, fixed camera, rising camera](rising_camera.jpg)

- **The view from above is repaired.** With a fixed camera the scalp gets blotches, the collar frays, and dark crumbs float beside the shoulders. By PSNR that is even worse than the blurry start.
- **The other sides do not suffer.** They get better as well, although each height has fewer frames. Only LPIPS from the back is slightly worse. These pictures include some from 20 degrees up, which the fixed camera never saw.
- **It costs about the same**: 16 minutes of training on an A40 for each, and a few more to find the movements.

## Limits

- One character and one run each. It is a made-up video: the face is frozen, the outlines are perfect, nothing is blurred, and the light is soft.
- It has not been tried on a real video, because we have none that is filmed like this.
- The camera must keep its zoom, and the first frame must show the front from the place that is given in `camera.json`.
- Under the chin there is still nothing to go by. A camera that starts lower would help.
