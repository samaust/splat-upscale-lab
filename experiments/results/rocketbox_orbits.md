# One AI orbit and four clips over and under a person

2026-12-28, one A40, `experiments/rocketbox_orbits.sh` with Male_Adult_13. MiniMax H3 got four true pictures of the character (front, both sides, back) and made an orbit and four vertical clips of 124 frames each ([`methods/multi_orbit`](../../methods/multi_orbit)). COLMAP placed all 310 frames that were used, with an error of 1.0 pixel.

| Splat | Fitted to |
| --- | --- |
| `orbit` | The orbit alone |
| `averaged` | All 310 frames, as if the clips agreed |
| `corrected` | All frames of the orbit, the others only from 30° above or below, with a correction for each clip and camera |
| `ceiling` | Clips that were drawn from the character itself, so they agree perfectly |

## Scores

The whole body, on views between the four pictures. "Above" is 35° up and "below" 30° down, each from eight sides.

| Splat | PSNR front ↑ | Side | Back | Above | Below | LPIPS front ↓ | Side | Back | Above | Below |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `orbit`, two runs | 23.0 | 20.0 | 23.0 | 20.7 | 20.8 | 0.115 | 0.203 | 0.139 | 0.191 | 0.192 |
| `averaged` | **23.5** | **21.2** | **23.6** | **21.7** | **21.7** | 0.135 | 0.239 | 0.163 | 0.207 | 0.205 |
| `corrected`, two runs | 23.3 | 20.1 | 23.5 | 21.0 | 21.1 | **0.113** | **0.200** | **0.137** | **0.174** | **0.178** |
| `ceiling` | 29.2 | 26.5 | 29.9 | 29.1 | 26.7 | 0.025 | 0.049 | 0.037 | 0.039 | 0.043 |

The head in close-up:

| Splat | Likeness ↑ | PSNR face ↑ | From above | LPIPS face ↓ | From above |
| --- | ---: | ---: | ---: | ---: | ---: |
| `orbit`, two runs | 0.75, 0.69 | 19.6 | **19.1** | **0.424** | **0.521** |
| `averaged` | 0.62 | 19.5 | 17.7 | 0.462 | 0.541 |
| `corrected`, two runs | 0.73, 0.67 | **19.9** | 18.9 | 0.441 | 0.523 |
| `ceiling` | 0.94 | 21.8 | 21.5 | 0.307 | 0.346 |

- **The body is better, most of all from above and below.** LPIPS drops by 7 to 9 % there, in both runs. In the pictures, the fringes on the sleeves are gone, and so is the coloured noise that the orbit alone leaves on top of the head and under the shoes.
- **The head does not score better.** Seen from above it now has hair instead of noise, but soft hair, and that counts the same. The face is equal within chance.
- **`averaged` has the best PSNR and the worst LPIPS.** It is blurred: PSNR forgives blur more than edges that are a little off.
- **The gap to `ceiling` is much larger than any difference between the methods.** The same tools with clips that agree give 29 dB and a likeness of 0.94. What is missing comes from H3. It draws parts of the body 4 to 7 cm apart from clip to clip, and a face is only about 60 pixels wide in it.

## What the corrections do

| Clip | Moved on average | Moved most, 1 point in 100 | Frames left out, `averaged` | `corrected`, all frames |
| --- | ---: | ---: | ---: | ---: |
| 0° | 0.8 cm | 4.3 cm | 25.4 dB | 28.8 dB |
| 90° | 1.4 cm | 6.6 cm | 19.5 dB | 23.4 dB |
| 180° | 1.1 cm | 4.7 cm | 22.8 dB | 27.4 dB |
| 270° | 1.1 cm | 6.6 cm | 20.7 dB | 25.5 dB |

The colours differ by less than 1 %. With perfect clips the corrections stay at 0.1 cm.

With the corrections alone, on all frames, the likeness was only 0.62. 248 of the 310 frames are from vertical clips, many of them near eye level, and they outvoted the orbit. Half of the training for the orbit, and vertical frames only from 30° up or down, brought it back to 0.73. 70 % and 40° gave about the same (0.71). Small corrections of each camera then lowered LPIPS a little more. These are the defaults of `tools/fit_clips.py` now.

## What went wrong

The clip from 90° first started from the front instead of the side, and only turned to the side at the end. COLMAP placed it correctly anyway. `make_clips.py` now compares the first and the last frame with the pictures and tries another seed. The second try was right.

H3 also made the grey background nearly black. The outlines were clean, but had a dark rim, which `find_cameras.py` now removes.

## Limits

One character and one set of clips. The settings were chosen on the same views that they are scored on. The four pictures were perfect: a real person who turns around moves a little between them.

One set of clips takes 45 minutes on an A40, each fit 5 to 10. There are no pictures here because of the [licence of H3](../../methods/multi_orbit/README.md#licences).
