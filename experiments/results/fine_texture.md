# Pores and stubble with smaller Gaussians

The [test on real people](real_scans.md) ended with no method bringing back pores or the weave of cloth, although the photos show them. This finds the reason and a remedy, on the same four scans (HSRD-100, CC BY 4.0) at 2048 pixels.

**On the face it works.** Pores, stubble, eyelashes and knitting come back, and Face LPIPS falls from 0.296 to 0.247, for all four people. **On clothes it does not**, because SeedVR2 draws no weave that smaller Gaussians could show.

| Method | Likeness ↑ | Face LPIPS ↓ | Body LPIPS ↓ | Face texture ↑ | Body texture ↑ | Face PSNR ↑ | Body PSNR ↑ | Millions of Gaussians | File, MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SeedVR2 | 0.952 | 0.409 | 0.179 | 0.112 | 0.683 | 26.51 | 30.75 | 0.2 | 61 |
| SeedVR2, finer | 0.956 | 0.416 | 0.178 | 0.115 | 0.687 | 26.60 | 30.85 | 0.8 | 188 |
| 3 photos, body from SeedVR2 | **0.983** | 0.296 | 0.176 | **0.319** | 0.658 | **26.49** | 29.56 | 0.5 | 112 |
| 3 photos, body from SeedVR2, finer | 0.982 | **0.247** | **0.174** | 0.239 | 0.659 | 25.70 | 29.67 | 1.4 | 342 |

*Texture* is new: how well detail of a few pixels matches the truth, from 0 to 1, in the views that no photo shows.

**The detail is there, but in this first run a little out of place.** A second run, [below](#second-run-letting-the-photos-find-the-depth), improves that. Texture and PSNR on the face got worse, for all four people. Both compare pixel by pixel, so a sharp pore a few pixels beside the true one counts as worse than a smooth cheek. The skin looks right, but it is not an exact copy between the photos. The likely reason is that the new layer starts slightly too high or too low, because it is laid on a fog. A short trial on two people fits that: when the shapes may change only a third as fast, so that the refit corrects less, texture falls further, from 0.19 to 0.10 and from 0.17 to 0.11.

| Face LPIPS ↓ | HSR0015-Body-054 | HSR0040-Body-004 | HSR0042-Body-003 | HSR0102-Body-034 |
| --- | ---: | ---: | ---: | ---: |
| 3 photos, body from SeedVR2 | 0.257 | 0.259 | 0.395 | 0.273 |
| the same, finer | 0.253 | 0.217 | 0.275 | 0.242 |

## Why skin stayed smooth

The Gaussians are too coarse. AnchorSplat shows the face with Gaussians about 5 mm wide, some 26 pixels of the photos. The refit adds more only where pictures disagree a lot, and pores are too faint for that: on a small piece of skin it went from 203 to 205. Making it add ten times as easily gave 319 and no more detail.

## What was tried

1. **Cutting the Gaussians into small ones** worked on a square of 17 mm of skin: texture rose from 0.26 to 0.70. On a whole head it brought the stubble back, but the edges crumbled, the hair got holes, and a red streak appeared at the nose. AnchorSplat shows skin as a fog of many faint Gaussians, most of them about 10 % opaque, and cutting a fog leaves small ones at every depth. It took 2.7 million, and still more were needed. Face LPIPS was 0.288, against 0.217 with the layer.
2. **A layer on the skin** is what `--finer` in `tools/sharpen_face.py` does now. It puts one small flat Gaussian where the photos see the fog, for every 3 by 3 pixels, with the colour of the photo that sees that place best. The fog moves behind it, as a lining. That takes about 450,000. The refit then only has to correct them.
3. **How fast the shapes may change** matters: at 0.4 of the usual speed, the edges crumble with the layer too. At 0.1, the usual value for three photos, they stay clean. At 0.03, Face LPIPS is slightly better still (0.211 instead of 0.217, and 0.238 instead of 0.253), but the detail is further out of place.

For the body, `--finer` in `tools/refine_splat.py` cuts the Gaussians, joins the pieces in the same place, and shortens instead of cutting the sides that point away from the camera. That makes 0.5 to 0.6 million instead of 3.4 million, with practically the same scores for the one person where both were made.

## Second run: letting the photos find the depth

`--finer` in `tools/sharpen_face.py` now moves the layer before the refit starts. For every place on the skin it tries depths in front of and behind the fog, and takes the one where the three photos show the same pores. Places that only one photo sees go along with their surroundings.

A second run compared the heads with and without this, on the same four people. Bodies are AnchorSplat's here, so only the face is scored:

| Method | Likeness ↑ | Face LPIPS ↓ | Face texture ↑ | Face SSIM ↑ | Face PSNR ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 photos | 0.981 | 0.298 | 0.312 | **0.854** | **26.35** |
| the same, finer, first run's way | 0.983 | 0.249 | 0.222 | 0.827 | 25.47 |
| the same, finer, depth from the photos | **0.989** | **0.241** | **0.342** | 0.846 | 24.85 |

| Face texture ↑ | HSR0015-Body-054 | HSR0040-Body-004 | HSR0042-Body-003 | HSR0102-Body-034 |
| --- | ---: | ---: | ---: | ---: |
| 3 photos | 0.252 | 0.289 | 0.248 | 0.460 |
| the same, finer, first run's way | 0.172 | 0.160 | 0.232 | 0.323 |
| the same, finer, depth from the photos | 0.247 | 0.325 | 0.327 | 0.469 |

**The pores are now closer to their true place.** Texture, SSIM, LPIPS and likeness are better than with the first run's way for all four people. The outline of the cheek and the bridge of the nose have the right shape again, which the first way ate away.

**PSNR fell for three of the four people**, by 0.5 to 1.1 dB. The likely reason is the edges: the outline is still a little crumbly, and HSR0015-Body-054 has a patch of skin colour where thin strands of hair hang in front of the far cheek, and a dark spot beside the nose. Hair in front of skin has no single depth to find.

The run took 1.5 hours on an A40 and about $0.90. The matching itself adds only seconds to a refit of 7 to 8 minutes, with two at a time on the card.

Before that, the idea was checked on HSR0042-Body-003, where the scan tells the true skin. In place of AnchorSplat's fog, the start was the true surface, blurred, with waves of 3 mm added. The typical distance from the true skin fell from 1.48 to 0.77 mm. What stays wrong is mostly hair, ears, the sides of the nose, the rim of the hat, and the cheeks near the ears, which only one photo sees.

## Since the second run: cleaner outlines

**Not run on a GPU yet, so the tables above are without it.** Two changes against the crumbs, checked on HSR0042-Body-003 on a CPU:

1. **Shapes change only 0.03 times as fast with `--finer`**, instead of 0.1. The refit moves every small Gaussian on its own, so they drift off the skin one by one. In a refit of two squares of 17 mm on the cheek, LPIPS from an angle beyond the photos fell from 0.244 to 0.195 and from 0.230 to 0.201. From a second angle there was no clear difference. In the first run 0.03 put the pores further out of place, but then the layer still lay at the wrong depth.
2. **What another photo sees past is left out**: Gaussians that would float in front of the background, or 15 mm in front of the skin, in another photo. That removes 2 % of the layer, and 9 to 36 % of what is drawn outside the person, before the refit.

These squares did not show the crumbs as strongly as the real run, so a real run has to tell how much is left. There is no example here for hair in front of skin.

## Limits

One run, so nothing here is clear by the scoreboard's rule. The layer was developed on HSR0040-Body-004 during this run; the other three were made once, with the same settings. The photos have exactly known cameras and the same light as the splat. With ordinary photos, whose cameras are estimated, the pores of two photos may not meet. Files are three times as large.

The run took about 4 hours on an A40 and $2.40, of which about half went into the first two attempts and their corrections. For one person, the finer head takes 6 to 7 minutes and the finer body 10 to 14, while two or three jobs share the card. The enlarging by SeedVR2 comes on top.

`ONLY="low anchorsplat seedvr2 photos3_body seedvr2_finer photos3_body_finer" experiments/real_scans.sh` runs all of this. The pictures are not in this repository, because they show real people.
