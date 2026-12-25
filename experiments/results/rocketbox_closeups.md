# Real close-ups on Male_Adult_13

2026-12-24, one A40. Each splat is refitted to a few true close-ups of the head, 4000 steps, about 2.5 minutes. The body is held in place by the low-resolution film. Same scoring views as [the first experiment](rocketbox.md); no close-up is closer than 12 degrees to one of them.

| Splat | Photos | Body PSNR ↑ | Face PSNR ↑ | Face LPIPS ↓ | Likeness ↑ | Front | 30° | 60° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anchorsplat`: starting point | 0 | **32.39** | 22.73 | 0.376 | 0.853 | 0.859 | 0.849 | 0.850 |
| `anchor_1` | 1 | 28.07 | 19.51 | 0.372 | 0.804 | 0.862 | 0.774 | 0.662 |
| `anchor_1_slow` | 1 | 31.17 | 23.74 | 0.330 | 0.915 | 0.955 | 0.895 | 0.819 |
| `anchor_3` | 3 | 29.68 | 21.99 | 0.250 | 0.932 | 0.949 | 0.924 | 0.908 |
| `anchor_3_slow` | 3 | 31.22 | **25.60** | 0.262 | 0.952 | 0.953 | 0.952 | 0.936 |
| `anchor_8` | 8 | 31.26 | 25.46 | **0.236** | **0.978** | 0.977 | 0.978 | 0.967 |
| `ceiling`: fitted to 120 full-size images | | 39.12 | 24.19 | 0.301 | 0.954 | 0.957 | 0.952 | 0.956 |

Bold marks the best result, leaving out the ceiling. Likeness is a face recognition score (`tools/likeness.py`), also split by how far the view is from the front; a different man (Male_Adult_02) gives -0.09. `slow` means `--shape-rate 0.1`: shapes change 10 times more slowly than colours.

![Faces](rocketbox_closeups_face.jpg)

In the picture, "1 close-up, first try" is `anchor_1`; "1 close-up" and "3 close-ups" are the `slow` runs.

## What it shows

- **Real photos bring the person back; no upscaler here did.** Three photos (front and both sides) are enough for a sharp face that is clearly him. Eight are hard to tell from the truth.
- **The ceiling is not a limit for the face.** It was fitted to full-body images, in which the face is small. The close-ups show more of it.
- **One photo works from the front, not from the side.** `anchor_1_slow` is good within about 30 degrees. Past that the cheek is streaky, with stray dark strokes, and its likeness is below the untouched AnchorSplat result.
- **With few photos, protect the shape.** One view says little about depth, so at full speed the refit bends the head to match it. Slowing the shape changes fixed most of that.

## How slow should shapes change?

With one photo:

| `--shape-rate` | Body PSNR ↑ | Face PSNR ↑ | Face LPIPS ↓ | Likeness ↑ | 60° |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 28.07 | 19.51 | 0.372 | 0.804 | 0.662 |
| 0.1 | 31.17 | 23.74 | **0.330** | **0.915** | **0.819** |
| 0.03 | 31.69 | **23.97** | 0.339 | 0.903 | 0.772 |
| 0: colours only | **31.77** | 23.09 | 0.361 | 0.832 | 0.741 |

0.1 was picked using the same views that score it, so its lead over 0.03 may be chance. The gain over 1 is much larger and shows clearly in the pictures.

## Starting from the SeedVR2 result

| Splat | Photos | Face PSNR ↑ | Face LPIPS ↓ | Likeness ↑ |
| --- | ---: | ---: | ---: | ---: |
| `ai` | 0 | 23.50 | 0.356 | 0.699 |
| `ai_1` | 1 | 19.63 | 0.388 | 0.799 |
| `ai_3` | 3 | 21.56 | 0.293 | 0.928 |
| `ai_8` | 8 | 25.57 | 0.279 | 0.963 |

The photos replace most of the invented face, with a quarter of the Gaussians. AnchorSplat is still the slightly better start. `ai_8` has a small cloud of specks under the chin.

## When the photos' cameras are slightly wrong

Three photos, with each camera moved by 1 degree and 1 cm. Real photos need estimated positions, which are never exact.

| Splat | Face PSNR ↑ | Face LPIPS ↓ | Likeness ↑ |
| --- | ---: | ---: | ---: |
| `anchor_3`: exact cameras | 21.99 | 0.250 | 0.932 |
| `anchor_3_moved` | 18.28 | 0.323 | 0.826 |
| `anchor_3_corrected`: with `--correct-cameras` | 17.43 | 0.339 | 0.887 |

An error this small undoes the gain in likeness and leaves double edges. Correcting the cameras during the refit recovers about half of the likeness, but not the pixel scores, probably because the head and the cameras can drift together. This was only tried at full shape speed.

## Limits

One character, one run per setting. The photos have the same lighting, expression and pose as the splat, which real photos will not. The recognition model was trained on photos of real people.
