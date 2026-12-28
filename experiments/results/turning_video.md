# Fitting a splat to a whole video of a turning person

2026-12-25, one A40. Instead of sharpening a splat with a few frames, `tools/fit_video.py` fits it to frames all along the turn. The splat made from a single frame is only the start. Each frame gets its own pose for the body and for the head, because people turn their head first. The view-dependent colours hold the shading, which stays with the room while the person turns.

Scores cover the head, on frames that were kept out of the fit: 0 to 50 degrees from the front, 50 to 115 (side) and beyond (back). For every splat, the pose in these frames is found anew.

## A made-up video, where the truth is known

`experiments/rocketbox_turning.sh`: Male_Adult_13 turns once in 12 seconds. The start is a splat fitted to 256-pixel pictures. 68 frames for the fit, 10 kept out.

| | Mean error | Worst |
| --- | ---: | ---: |
| Turn of the body | 0.6° | 1.2° |
| Turn of the head | 0.5° | 1.5° |
| Place of the body | 19 mm | 32 mm |

| Splat | Likeness ↑ | PSNR front ↑ | Side | Back | LPIPS front ↓ | Side | Back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `low`: start | 0.596 | 23.3 | 23.5 | 24.8 | 0.159 | 0.189 | 0.186 |
| `turning`: fitted to the video | **0.998** | **36.3** | **33.0** | **32.8** | **0.006** | **0.013** | **0.022** |

![Kept-out frames](turning_video.jpg)

Against the usual test pictures of this character, with other lighting and camera heights from -10 to 20 degrees, likeness rises from 0.455 to 0.925.

## A real person

`experiments/real_person_video.sh`, on the [video](https://www.pexels.com/video/a-man-wearing-shirt-while-turning-around-9558217/) from the [earlier test](real_person.md). 57 frames for the fit, 11 kept out, the nearest 4 frames away. His pictures are not in this repository.

| Splat | Likeness ↑ | PSNR front ↑ | Side | Back | LPIPS front ↓ | Side | Back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `splat`: from one frame | 0.840 | 23.1 | 19.7 | 21.8 | 0.119 | 0.163 | 0.159 |
| `eight`: that one, upscaled and sharpened with eight frames | 0.940 | 24.9 | 20.8 | 21.6 | 0.086 | 0.167 | 0.170 |
| `video`: fitted to the whole video | **0.945** | **29.5** | **30.2** | **30.0** | **0.052** | **0.057** | **0.058** |

- **The sides and the back become real.** Before, they were what the orbit model imagined. The profile, the curls and the neck are now his.
- **From the front it is about as good as the eight-frame version** in likeness, and closer in detail.
- **The eight-frame version is damaged at the back**: dark specks in the hair and a torn collar, in one run even a hole. No photo shows the back, and the earlier test only looked at the face. For a splat that will be seen from all sides, use the video.
- **The body works too.** Shirt, arms and hands stay sharp, although they move a little during the turn.
- **It is smaller**: 392,000 Gaussians and 64 MB, against 642 MB.

With cameras found on the first splat and then kept, as in the earlier test, the video version seems worse from the front: likeness 0.923 against 0.956. Its head settled in a slightly different place, and that scoring takes it for an error.

## Limits

- The video has one camera height. From 30 degrees above, the face still shows ghosting, and the top of the head comes from the start splat. [More heights](camera_heights.md) fix that, for example with [a rising camera](rising_camera.md). [AI clips](real_person_orbits.md) can also fill in the top, as a guess.
- The turn must be slow, with a still face, in front of a fixed camera, and the first frame must be the one the start splat was made from.
- One run each. The real fit takes 17 minutes on an A40, and the whole way from the video about 40.
