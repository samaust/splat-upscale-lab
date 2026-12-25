# Ordinary photos with unknown cameras on Male_Adult_13

2026-12-25, one A40, `experiments/rocketbox_snapshots.sh`. The photos look as if someone took them by hand: upright, tilted, off-centre, from 0.7 to 2.5 m, with a busy background, three kinds of lighting and no zoom information. They are still computer-generated, so their true cameras are known. `tools/locate_photos.py` had to find them from the photo and the AnchorSplat result alone.

## Where the photos were taken from

| Photo | On the face | Viewing angle | Position | Zoom |
| ---: | ---: | ---: | ---: | ---: |
| 0: front | 1.4 mm | 1.3° | 5 cm | x0.97 |
| 1: left | 2.2 mm | 2.3° | 5 cm | x1.04 |
| 2: right | 2.5 mm | 2.6° | 47 cm | x1.33 |
| 3: close, warm light | 1.8 mm | 1.5° | 2 cm | x1.03 |
| 4: far, cool light | 1.3 mm | 1.2° | 268 cm | x2.09 |
| 5: from above, light from the side | 2.0 mm | 1.9° | 11 cm | x1.09 |

"On the face" is how far a point of the face lands from where it should be. That is what matters for the refit. Distance and zoom are hard to tell apart from a face alone, so the position can be far off while the face still lines up.

![Check](rocketbox_snapshots_check.jpg)

From left to right: the splat, the photo after cutting it out and turning it towards the head, and both in squares.

## The refit

| Splat | Face PSNR ↑ | Face LPIPS ↓ | Likeness ↑ | Front | 30° | 60° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `anchorsplat`: starting point | 22.58 | 0.378 | 0.809 | 0.837 | 0.795 | 0.816 |
| `one`: front photo and two AI side views | 22.51 | 0.303 | 0.876 | 0.909 | 0.860 | 0.841 |
| `three`: three photos | 21.86 | 0.287 | 0.952 | 0.967 | 0.944 | 0.914 |
| `corrected`: the same with `--correct-cameras` | 23.16 | 0.288 | 0.945 | 0.957 | 0.939 | 0.920 |
| `known`: three close-ups with their true cameras | **25.35** | **0.257** | **0.958** | 0.966 | 0.954 | 0.914 |

![Faces](rocketbox_snapshots_face.jpg)

- **Three ordinary photos look as good as three with known cameras.** Likeness is within the noise, which is about 0.03 between runs.
- **The pixel scores are lower.** The whole face sits a millimetre or two from its true place. PSNR punishes that, although it cannot be seen.
- **`--correct-cameras` makes little difference.** It is off by default.
- **One photo works too.** The scores are a little lower than with the true camera (0.876 against 0.895 and 0.921 in earlier runs), which may also be noise. One of the four AI tries turned the head the other way; it was recognised by its large shift and left out.

## What went wrong at first

The first version was tested without a GPU, on a splat sampled from the 3D model. There it was 1 to 2 mm off. On the real AnchorSplat result it was 4 to 8 mm off, and refused all six photos. Two causes:

- **AnchorSplat is see-through.** Its head is a stack of faint layers, and an ordinary depth map gives their average, 7 mm below the skin. The tool now looks for the front of the outermost layers.
- **Gaussians are wide.** One that covers a pixel can have its middle several millimetres to the side. Now only the depth comes from the splat, and the direction from the pixel.

Face landmarks turned out to be up to 5 mm off on a blurry face, so they are only used to get close. Comparing the pictures does the rest.

## Limits

One character. The settings were improved on these same six photos. A real person adds what is missing here: another expression, other hair or clothes, lens distortion, and a splat whose own shape is wrong. In a test with a shape error of 3 mm, the cameras were about 3 mm off. The photos need the face turned at most about 50 degrees from the front.
