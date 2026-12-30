# Four real people: a head from three photos on the body of SeedVR2

2026-12-30, one A40. [The scoreboard](scoreboard.md) used computer-generated people. This test uses [detailed scans of four real people](../../data/scans) (HSRD-100 by Digital Reality Lab, CC BY 4.0), with true pictures of 2048 pixels instead of 1024. The start is fitted to 120 photos of 512 pixels. Everything was made once.

**Short answer: the combination works.** `sharpen_face.py --body` keeps the face of the three photos and the body of SeedVR2, and no seam is visible at the neck. The gain on the body is small, and no method brings back pores or the weave of cloth.

## Averages

| Needs | Method | AI | Likeness ↑ | Face LPIPS ↓ | Body LPIPS ↓ | Face PSNR ↑ | Body PSNR ↑ | Minutes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| splat | The splat as it is | no | 0.804 | 0.409 | 0.174 | 19.93 | 23.65 | 0 |
| splat | AnchorSplat | yes | 0.958 | 0.416 | 0.191 | 25.99 | 26.38 | 0 |
| splat | Video upscaling with SeedVR2 | yes | 0.953 | 0.411 | 0.178 | 26.51 | 30.78 | 32 |
| 3 photos | 3 photos | no | 0.981 | 0.298 | 0.186 | 26.15 | 26.04 | 12 |
| 3 photos | 3 photos, body from SeedVR2 | yes | 0.982 | 0.297 | 0.175 | 26.37 | 29.54 | 40 |
| 3 photos | 3 photos, all from SeedVR2 | yes | 0.964 | 0.358 | 0.177 | 26.23 | 29.89 | 37 |

## What it shows

- **The face stays as good as with the three photos alone:** likeness 0.982 and 0.981, face LPIPS 0.297 and 0.298.
- **The body gets better for three of the four people.** For them its LPIPS is lower than with the photos alone in all 20 views (AnchorSplat's body). For the fourth, `HSR0040-Body-004`, it is lower in only 6 of 20: SeedVR2 leaves faint coloured stains on his plain jacket. Body PSNR is higher for all four, 29.5 against 26.0 on average.
- **Do not put the photos on SeedVR2's own head.** That makes the face softer for all four (face LPIPS 0.358), as in [an earlier test](rocketbox_closeups.md).
- **By body LPIPS, nothing beats the splat as it is** (0.174, the combination 0.175). In the scoreboard SeedVR2 halved it. Here the start has twice as many pixels, and real cloth has fine texture that AI replaces with smooth areas. The start does have stray needles and wrong colours, which PSNR shows (23.7).
- **Without photos, the face is hardly helped:** face LPIPS is 0.41 before and after AnchorSplat and SeedVR2, though the likeness rises from 0.80 to about 0.96.
- **SeedVR2 invents:** it garbles the small lettering on the green jacket, draws thicker eyebrows, and turns stubble into a grey moustache.
- **Even three photos do not bring back pores.** The refit smears the finest skin detail into short strokes.

## For each person

### Likeness for each character ↑

| Method | HSR0015-Body-054 | HSR0040-Body-004 | HSR0042-Body-003 | HSR0102-Body-034 |
| --- | ---: | ---: | ---: | ---: |
| The splat as it is | 0.723 | 0.839 | 0.758 | 0.896 |
| AnchorSplat | 0.963 | 0.973 | 0.922 | 0.973 |
| Video upscaling with SeedVR2 | 0.945 | 0.957 | 0.935 | 0.973 |
| 3 photos | 0.979 | 0.987 | 0.973 | 0.987 |
| 3 photos, body from SeedVR2 | 0.979 | 0.987 | 0.976 | 0.986 |
| 3 photos, all from SeedVR2 | 0.965 | 0.969 | 0.946 | 0.977 |

### Face LPIPS for each character ↓

| Method | HSR0015-Body-054 | HSR0040-Body-004 | HSR0042-Body-003 | HSR0102-Body-034 |
| --- | ---: | ---: | ---: | ---: |
| The splat as it is | 0.384 | 0.384 | 0.472 | 0.395 |
| AnchorSplat | 0.402 | 0.389 | 0.486 | 0.388 |
| Video upscaling with SeedVR2 | 0.401 | 0.387 | 0.470 | 0.386 |
| 3 photos | 0.258 | 0.259 | 0.396 | 0.277 |
| 3 photos, body from SeedVR2 | 0.257 | 0.261 | 0.393 | 0.276 |
| 3 photos, all from SeedVR2 | 0.324 | 0.324 | 0.440 | 0.342 |

### Body LPIPS for each character ↓

| Method | HSR0015-Body-054 | HSR0040-Body-004 | HSR0042-Body-003 | HSR0102-Body-034 |
| --- | ---: | ---: | ---: | ---: |
| The splat as it is | 0.150 | 0.178 | 0.214 | 0.152 |
| AnchorSplat | 0.169 | 0.201 | 0.231 | 0.163 |
| Video upscaling with SeedVR2 | 0.150 | 0.201 | 0.214 | 0.148 |
| 3 photos | 0.163 | 0.195 | 0.226 | 0.159 |
| 3 photos, body from SeedVR2 | 0.147 | 0.197 | 0.211 | 0.145 |
| 3 photos, all from SeedVR2 | 0.149 | 0.199 | 0.213 | 0.147 |

## Cost

About $1.65 for 2.8 hours on an A40, with installs and rendering. At 2048 pixels SeedVR2 needs 35 GB of GPU memory, and with its refit about half an hour per person while other jobs share the card.

## Limits

One run, so there is no measure of chance here, and by the scoreboard's rule nothing is clearly ahead. On the face, the combination and the photos alone differ by no more than equal runs did there. The photos have the same light as the splat and exactly known cameras. The true pictures show a scan, with its own faults, for example in the hair.

`experiments/real_scans.sh` runs all of this. The pictures are not in this repository, because they show real people.
