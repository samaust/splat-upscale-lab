# The scoreboard: every method on four characters

2026-12-30, one A40. Until now the scores against the truth came from one or two characters, and mostly from one run. Here every method gets the same start, on four computer-generated people, and everything is made twice with other random numbers.

**Short answer: take three sharp photos of the face, and use no AI.** That gives the sharpest and most exact face for every character. AI is worth it when there are fewer photos:

| You have | Use | Why |
| --- | --- | --- |
| Only the splat | [SeedVR2](../../methods/video_upscale) | Clearly the best face and body LPIPS, but the likeness stays low and the eyes can change colour |
| 1 sharp photo of the face | [Qwen](../../methods/side_views) | Clearly the best face LPIPS. Adding EDGAR makes it softer, and the likeness is not reliably better |
| 3 sharp photos of the face | The photos alone | Clearly the best face LPIPS. EDGAR makes the face softer, at about the same likeness |
| The small photos that the splat was made from | [SplatSuRe](../../methods/splatsure) | Clearly the best body LPIPS. Without AI, drawing large while fitting is second there and five times as fast |

![The four faces from the side](scoreboard.jpg)

From the second run. The view is one that no method was given.

## Averages

| Needs | Method | AI | Likeness ↑ | Face LPIPS ↓ | Body LPIPS ↓ | Face PSNR ↑ | Body PSNR ↑ | Minutes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| splat | The splat as it is | no | 0.521 ± 0.035 | 0.420 ± 0.001 | 0.132 ± 0.000 | 17.28 ± 0.11 | 20.88 ± 0.04 | 0 |
| splat | Gaps filled | no | 0.696 ± 0.008 | 0.469 ± 0.000 | 0.192 ± 0.000 | 24.36 ± 0.05 | 29.14 ± 0.02 | 0 |
| splat | AnchorSplat | yes | 0.702 ± 0.033 | 0.369 ± 0.001 | 0.084 ± 0.001 | 22.14 ± 0.23 | 30.67 ± 0.24 | 0 |
| splat | Video upscaling with SeedVR2 | yes | 0.732 ± 0.026 | 0.327 ± 0.001 | 0.069 ± 0.001 | 23.52 ± 0.22 | 30.86 ± 0.05 | 12 |
| 1 photo | 1 photo | no | 0.833 ± 0.013 | 0.315 ± 0.005 | 0.085 ± 0.001 | 23.50 ± 0.14 | 30.06 ± 0.17 | 6 |
| 1 photo | 1 photo + EDGAR | yes | 0.862 ± 0.012 | 0.306 ± 0.002 | 0.083 ± 0.001 | 24.00 ± 0.14 | 30.37 ± 0.21 | 12 |
| 1 photo | 1 photo + Qwen | yes | 0.863 ± 0.013 | 0.282 ± 0.007 | 0.083 ± 0.001 | 22.72 ± 0.15 | 30.26 ± 0.25 | 14 |
| 1 photo | 1 photo + Qwen + EDGAR | yes | 0.868 ± 0.019 | 0.301 ± 0.003 | 0.083 ± 0.001 | 23.10 ± 0.06 | 30.42 ± 0.23 | 18 |
| 3 photos | 3 photos | no | 0.946 ± 0.010 | 0.240 ± 0.001 | 0.082 ± 0.001 | 25.32 ± 0.07 | 30.01 ± 0.20 | 6 |
| 3 photos | 3 photos + EDGAR | yes | 0.938 ± 0.007 | 0.273 ± 0.002 | 0.081 ± 0.001 | 25.65 ± 0.17 | 30.39 ± 0.20 | 12 |
| original photos | Drawn large while fitting | no | 0.800 ± 0.015 | 0.359 ± 0.002 | 0.065 ± 0.000 | 25.82 ± 0.07 | 35.15 ± 0.01 | 10 |
| original photos | SRGS | yes | 0.754 ± 0.006 | 0.334 ± 0.001 | 0.068 ± 0.000 | 23.96 ± 0.07 | 37.04 ± 0.02 | 46 |
| original photos | SplatSuRe | yes | 0.845 ± 0.011 | 0.332 ± 0.001 | 0.050 ± 0.000 | 24.38 ± 0.02 | 37.76 ± 0.02 | 49 |
| truth | Fitted to the full-size photos | no | 0.924 ± 0.016 | 0.266 ± 0.001 | 0.013 ± 0.000 | 24.52 ± 0.12 | 39.17 ± 0.04 | 7 |

± is how far two runs for the same character are apart, on average. The minutes include what has to be made first, except the splat to improve. Three jobs shared the card most of the time, so alone they are faster. *Fitted to the full-size photos* is not a method, but shows what these cameras allow. The photos show the whole person, so the face is small even there, and three close-ups beat it on the face.

## Which method wins

The rule was fixed before the run. The best average wins. Another method is clearly behind if, for every character, even its best run is worse than the worst run of the best method. PSNR does not decide, because it rewards blur. Whoever has photos can also use the methods that need only the splat, so those take part in every group.

| You have | Measure | Best | Not clearly behind |
| --- | --- | --- | --- |
| Only the splat | Likeness | Video upscaling with SeedVR2 (0.732) | AnchorSplat, Gaps filled |
| Only the splat | Face LPIPS | Video upscaling with SeedVR2 (0.327) | none |
| Only the splat | Body LPIPS | Video upscaling with SeedVR2 (0.069) | none |
| The splat and 1 sharp photo | Likeness | 1 photo + Qwen + EDGAR (0.868) | 1 photo + Qwen, 1 photo + EDGAR, 1 photo |
| The splat and 1 sharp photo | Face LPIPS | 1 photo + Qwen (0.282) | none |
| The splat and 1 sharp photo | Body LPIPS | Video upscaling with SeedVR2 (0.069) | none |
| The splat and 3 sharp photos | Likeness | 3 photos (0.946) | 3 photos + EDGAR |
| The splat and 3 sharp photos | Face LPIPS | 3 photos (0.240) | none |
| The splat and 3 sharp photos | Body LPIPS | Video upscaling with SeedVR2 (0.069) | none |
| The original small photos | Likeness | SplatSuRe (0.845) | Drawn large while fitting |
| The original small photos | Face LPIPS | Video upscaling with SeedVR2 (0.327) | SplatSuRe, SRGS |
| The original small photos | Body LPIPS | SplatSuRe (0.050) | none |

## What it shows

- **Three real photos beat all AI on the face**, for every character and in both runs: likeness 0.946, where the best with one photo has 0.868.
- **With one photo, AI helps.** EDGAR raises the likeness for all four characters, and Qwen for three. The gain is small, 0.03 on average. Qwen's face is clearly sharper than EDGAR's.
- **Qwen and EDGAR together are not better than Qwen alone.** The face LPIPS is worse for every character, and the likeness is only better for one. One man in an earlier test had suggested otherwise.
- **SeedVR2 makes a crisp face, but not quite this person's.** The likeness of 0.73 is only a little above the 0.70 without AI. It gives several of them bright blue eyes.
- **The photo methods hardly change the body.** They start from AnchorSplat and only improve the head, so their body scores are AnchorSplat's. SeedVR2's body is better. A body from SeedVR2 with a head from photos could be the best of both. In [an earlier test](rocketbox_closeups.md#starting-from-the-seedvr2-result) on one man, photos on SeedVR2's own head gave a softer face than on AnchorSplat's, so the head should still come from there. That mix came later: [on four real people](real_scans.md) it kept the face and made the body a little better.
- **SplatSuRe beats drawing large on face and body LPIPS** for every character. In [the earlier test](rocketbox_photos.md), with close-ups among the photos, there was almost no difference. SplatSuRe's own program without AI is not in this table, so this does not show how much of it comes from the AI.
- **The new characters confirm the order.** For the two whom no method was set up on, the likeness from one photo is lower: by about 0.03 with AI, and 0.05 without. The winners are the same for both pairs, with one exception: from the splat alone, AnchorSplat has the better likeness for the two known ones, and SeedVR2 for the new ones.
- **Chance is about 0.01 to 0.03 for the likeness**, and at most 0.01 for LPIPS. The likeness of a blurry splat varies most: once by 0.09.

## Every score

Both runs, one after the other. Male_Adult_13 and Female_Adult_01 were used to set up the methods. Male_Adult_12 and Female_Adult_15 are new.

### Likeness for each character ↑

| Method | Female_Adult_01 | Female_Adult_15 | Male_Adult_12 | Male_Adult_13 |
| --- | ---: | ---: | ---: | ---: |
| The splat as it is | 0.521, 0.521 | 0.452, 0.481 | 0.468, 0.490 | 0.572, 0.660 |
| Gaps filled | 0.598, 0.597 | 0.675, 0.692 | 0.703, 0.701 | 0.806, 0.794 |
| AnchorSplat | 0.638, 0.687 | 0.575, 0.629 | 0.717, 0.734 | 0.824, 0.811 |
| Video upscaling with SeedVR2 | 0.743, 0.742 | 0.676, 0.720 | 0.806, 0.775 | 0.711, 0.683 |
| 1 photo | 0.848, 0.826 | 0.759, 0.767 | 0.855, 0.844 | 0.875, 0.886 |
| 1 photo + EDGAR | 0.854, 0.870 | 0.807, 0.821 | 0.876, 0.888 | 0.886, 0.892 |
| 1 photo + Qwen | 0.874, 0.882 | 0.821, 0.804 | 0.897, 0.875 | 0.872, 0.877 |
| 1 photo + Qwen + EDGAR | 0.876, 0.890 | 0.820, 0.789 | 0.907, 0.899 | 0.868, 0.892 |
| 3 photos | 0.942, 0.956 | 0.927, 0.937 | 0.947, 0.948 | 0.949, 0.962 |
| 3 photos + EDGAR | 0.937, 0.935 | 0.927, 0.926 | 0.950, 0.939 | 0.950, 0.938 |
| Drawn large while fitting | 0.721, 0.729 | 0.747, 0.776 | 0.811, 0.824 | 0.904, 0.894 |
| SRGS | 0.644, 0.651 | 0.752, 0.761 | 0.788, 0.784 | 0.826, 0.824 |
| SplatSuRe | 0.782, 0.760 | 0.842, 0.845 | 0.883, 0.872 | 0.884, 0.892 |
| Fitted to the full-size photos | 0.885, 0.904 | 0.933, 0.941 | 0.960, 0.940 | 0.923, 0.905 |

### Face LPIPS for each character ↓

| Method | Female_Adult_01 | Female_Adult_15 | Male_Adult_12 | Male_Adult_13 |
| --- | ---: | ---: | ---: | ---: |
| The splat as it is | 0.368, 0.366 | 0.426, 0.426 | 0.445, 0.445 | 0.442, 0.443 |
| Gaps filled | 0.425, 0.425 | 0.505, 0.505 | 0.478, 0.478 | 0.467, 0.468 |
| AnchorSplat | 0.317, 0.317 | 0.378, 0.380 | 0.398, 0.399 | 0.384, 0.381 |
| Video upscaling with SeedVR2 | 0.264, 0.263 | 0.327, 0.325 | 0.360, 0.359 | 0.359, 0.359 |
| 1 photo | 0.267, 0.270 | 0.293, 0.299 | 0.365, 0.359 | 0.331, 0.334 |
| 1 photo + EDGAR | 0.265, 0.264 | 0.295, 0.295 | 0.343, 0.339 | 0.323, 0.321 |
| 1 photo + Qwen | 0.242, 0.232 | 0.269, 0.277 | 0.318, 0.323 | 0.294, 0.298 |
| 1 photo + Qwen + EDGAR | 0.259, 0.252 | 0.293, 0.296 | 0.332, 0.335 | 0.321, 0.322 |
| 3 photos | 0.198, 0.197 | 0.210, 0.212 | 0.294, 0.293 | 0.259, 0.259 |
| 3 photos + EDGAR | 0.230, 0.227 | 0.252, 0.256 | 0.315, 0.316 | 0.295, 0.294 |
| Drawn large while fitting | 0.300, 0.301 | 0.374, 0.378 | 0.381, 0.381 | 0.377, 0.377 |
| SRGS | 0.281, 0.282 | 0.354, 0.353 | 0.345, 0.346 | 0.355, 0.355 |
| SplatSuRe | 0.277, 0.278 | 0.345, 0.345 | 0.354, 0.351 | 0.355, 0.353 |
| Fitted to the full-size photos | 0.208, 0.206 | 0.255, 0.254 | 0.302, 0.303 | 0.300, 0.301 |

### Body LPIPS for each character ↓

| Method | Female_Adult_01 | Female_Adult_15 | Male_Adult_12 | Male_Adult_13 |
| --- | ---: | ---: | ---: | ---: |
| The splat as it is | 0.126, 0.126 | 0.119, 0.120 | 0.146, 0.147 | 0.138, 0.138 |
| Gaps filled | 0.179, 0.179 | 0.170, 0.170 | 0.216, 0.216 | 0.202, 0.202 |
| AnchorSplat | 0.078, 0.080 | 0.055, 0.056 | 0.110, 0.111 | 0.089, 0.089 |
| Video upscaling with SeedVR2 | 0.058, 0.058 | 0.046, 0.046 | 0.089, 0.090 | 0.082, 0.083 |
| 1 photo | 0.080, 0.081 | 0.057, 0.059 | 0.112, 0.113 | 0.090, 0.091 |
| 1 photo + EDGAR | 0.078, 0.079 | 0.056, 0.057 | 0.109, 0.110 | 0.087, 0.088 |
| 1 photo + Qwen | 0.079, 0.079 | 0.056, 0.057 | 0.109, 0.110 | 0.088, 0.089 |
| 1 photo + Qwen + EDGAR | 0.078, 0.078 | 0.055, 0.057 | 0.108, 0.109 | 0.087, 0.088 |
| 3 photos | 0.077, 0.078 | 0.054, 0.055 | 0.109, 0.110 | 0.087, 0.088 |
| 3 photos + EDGAR | 0.076, 0.077 | 0.053, 0.054 | 0.108, 0.109 | 0.086, 0.087 |
| Drawn large while fitting | 0.062, 0.062 | 0.043, 0.043 | 0.086, 0.086 | 0.068, 0.068 |
| SRGS | 0.062, 0.062 | 0.034, 0.034 | 0.100, 0.100 | 0.078, 0.078 |
| SplatSuRe | 0.046, 0.046 | 0.021, 0.021 | 0.077, 0.077 | 0.055, 0.055 |
| Fitted to the full-size photos | 0.009, 0.009 | 0.008, 0.008 | 0.013, 0.014 | 0.021, 0.020 |

## Cost

About $6.60 for 10.7 hours on an A40, with installs and rendering. One run of the four characters took 5 hours, with up to three jobs side by side.

## Limits

Four computer-generated people in even light, with exactly known cameras. Two runs show roughly how much is chance, not precisely. The splat to improve was fitted to small photos and not made by AI, as many are in practice. All its photos are from the same distance, which is not what SplatSuRe is made for. EDGAR, SRGS and SplatSuRe may only be used for non-commercial purposes.

`experiments/scoreboard.sh` runs all of this ([how](../../README.md#the-scoreboard)).
