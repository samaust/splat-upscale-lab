# How many camera heights does a head need?

2026-12-25, one A40. A splat fitted to the [video of a turning person](turning_video.md) shows ghosting when seen from above, because that camera had one height. This test measures how much other heights help, on a real head.

`experiments/camera_heights.sh`, with person `002645310` of [Multiface](../../data/multiface): 146 usable cameras around a head, all at the same moment, with known positions. 29 are kept out and only used for scoring. All fits take 15,000 steps, about 4 minutes each.

| Fit | Cameras | Heights |
| --- | ---: | --- |
| `one` | 34 | A ring at the height of the face, -10° to 9° |
| `two-few` | 34 | Half of that ring, and half of a ring from 22° to 42° |
| `spread-few` | 34 | Evenly over -37° to 79° |
| `two` | 58 | Both rings |
| `spread` | 58 | Evenly over -38° to 79° |
| `all` | 117 | Every camera that is not kept out |

## The head

PSNR in a circle of 10 cm around the middle of the head (`--middle 0.6`), higher is better:

| Fit | From below | Level | From above, 19° to 36° | From the top, 51° to 81° |
| --- | ---: | ---: | ---: | ---: |
| `one` | 27.9 | 31.1 | 28.5 | 16.8 |
| `two-few` | 27.9 | 30.5 | 30.1 | 25.3 |
| `spread-few` | 29.9 | 30.3 | 28.9 | 27.7 |
| `two` | 28.2 | 31.5 | 31.1 | 25.7 |
| `spread` | 31.1 | 30.9 | 30.2 | 30.3 |
| `all` | **31.8** | **32.2** | **31.5** | **30.8** |

LPIPS, lower is better:

| Fit | From below | Level | From above | From the top |
| --- | ---: | ---: | ---: | ---: |
| `one` | 0.179 | **0.137** | 0.181 | 0.364 |
| `two-few` | 0.194 | 0.156 | 0.145 | 0.219 |
| `spread-few` | 0.169 | 0.161 | 0.152 | 0.165 |
| `two` | 0.184 | 0.145 | **0.133** | 0.208 |
| `spread` | 0.167 | 0.159 | 0.141 | 0.152 |
| `all` | **0.163** | 0.155 | 0.143 | **0.151** |

- **One height is not enough from above.** The hair breaks up, the face gets smears, and the shoulders dissolve. From the top, the hair is mostly noise.
- **A second ring repairs the view from above**, with no more cameras than before. It does little for the view from below, and the parting on top of the head is still missing.
- **Cameras at all heights also bring back the top and the underside.** With 34 cameras this is already better there than two full rings with 58.
- **The price is small.** With the same number of cameras, the level view loses 0.6 to 0.8 dB, and gets slightly softer.
- **More cameras help too**: from 34 to 117 at all heights adds 2 to 3 dB from every side.

For filming a person, this suggests a slow spiral from below the chin to above the head instead of one turn at one height. If two turns are easier: one at the height of the face and one from about 30° above. Neither has been tried with a single moving camera.

## The whole picture

With shoulders and clothes (`scores.md`), the order is much the same, but all numbers are lower: 22.9 with one height against 27.1 with two, from above. Two things weigh on them for every fit. The outlines are ragged where dark hair meets the dark background, and from the top, much of the picture is a body that the rings never saw.

## Limits

- One person, one moment, one run each.
- All pictures are from the same moment. When a person turns in front of one camera, small movements and errors in the poses come on top, and `tools/fit_video.py` has not been tried with more than one height.
- 117 cameras in good, even light, all in focus. A phone gives less.
- The single kept-out numbers vary a lot: from above, between 23 and 31 dB with `one`.

The person's pictures are not in this repository. Multiface is by Meta, CC BY-NC 4.0.
