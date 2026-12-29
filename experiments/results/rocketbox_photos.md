# Sharpening with the original photos: SRGS, SplatSuRe and no AI at all

2026-12-29, one RTX A5000. Some methods do not improve a splat but its photos: an AI enlarges each photo, and a new splat is fitted to those. [SRGS](../../methods/srgs) trusts the enlarged photos everywhere, [SplatSuRe](../../methods/splatsure) only where no nearer photo exists. Is that worth it?

Tested on Rocketbox Male_Adult_13 with 120 photos of only 256 pixels: half show the whole body, a quarter the upper body and a quarter the head. Everything is scored on true views of 1024 pixels that nothing was fitted to.

**Short answer: with many photos, AI is hardly needed.** Draw the splat at the large size while fitting, and reduce that drawing to compare it with the small photos:

```bash
python tools/fit_splat.py PHOTOS sharp.ply --set frames --close-ups --draw-size 1024 --steps 30000
```

![Face, trousers, and the face from 24 photos](rocketbox_photos.jpg)

## 120 photos

| Splat | AI | Body PSNR ↑ | Body LPIPS ↓ | Face PSNR ↑ | Face LPIPS ↓ | Likeness ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `low`: fitted the usual way | no | 23.72 | 0.116 | 26.06 | 0.297 | 0.971 |
| `anchorsplat`: `low`, upscaled without photos | yes | 26.23 | 0.093 | 22.22 | 0.313 | 0.861 |
| **`low_large`: drawn large while fitting** | **no** | 32.64 | 0.061 | 32.48 | 0.247 | 0.996 |
| **`low_large_long`: the same, 30,000 steps** | **no** | 32.42 | 0.047 | 32.85 | 0.208 | **0.997** |
| `small_only`: SplatSuRe's program without the enlarged photos | no | **33.30** | 0.039 | 32.69 | 0.224 | 0.996 |
| `splatsure_swinir` | SwinIR | 33.26 | 0.040 | 33.31 | 0.214 | 0.997 |
| `splatsure_swinir_1.7`: with threshold 1.7, not 1.1 | SwinIR | 33.27 | 0.044 | 33.31 | 0.216 | 0.996 |
| `splatsure_swinir_all`: the enlarged photos everywhere | SwinIR | 33.15 | 0.056 | **33.61** | 0.223 | 0.996 |
| `splatsure_seedvr2` | SeedVR2 | 32.97 | **0.037** | 33.08 | 0.210 | 0.995 |
| `splatsure_seedvr2_all` | SeedVR2 | 32.23 | 0.038 | 32.79 | **0.190** | 0.994 |
| `srgs` | SwinIR | 32.58 | 0.061 | 33.55 | 0.219 | 0.994 |
| `fit_swinir`: our own fit to the enlarged photos | SwinIR | 32.96 | 0.068 | 32.94 | 0.256 | 0.993 |
| `fit_swinir_long`: the same, 30,000 steps | SwinIR | 32.76 | 0.063 | 33.21 | 0.234 | 0.995 |
| `fit_seedvr2` | SeedVR2 | 32.02 | 0.062 | 32.26 | 0.247 | 0.987 |
| `refit_bicubic`: `low`, refitted to photos enlarged without AI | no | 29.94 | 0.166 | 29.20 | 0.366 | 0.971 |
| `refit_swinir` | SwinIR | 33.14 | 0.085 | 31.19 | 0.303 | 0.979 |
| `refit_seedvr2` | SeedVR2 | 32.21 | 0.067 | 30.91 | 0.270 | 0.965 |
| `refit_true`: `low`, refitted to the true large photos | no | 33.25 | 0.052 | 31.52 | 0.265 | 0.983 |
| `ceiling`: fitted to the true large photos | no | 32.55 | 0.030 | 33.55 | 0.201 | 0.995 |

A different person scores about -0.09 in likeness. Bold numbers are the best without the true large photos.

## 24 photos

Every fifth of the same photos.

| Splat | AI | Body PSNR ↑ | Body LPIPS ↓ | Face PSNR ↑ | Face LPIPS ↓ | Likeness ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `few_low` | no | 22.20 | 0.135 | 22.70 | 0.326 | 0.785 |
| `few_low_large` | no | 29.78 | 0.083 | 28.73 | 0.284 | 0.951 |
| `few_fit_swinir` | SwinIR | **30.35** | 0.079 | **28.76** | 0.283 | **0.952** |
| `few_fit_seedvr2` | SeedVR2 | 28.77 | **0.078** | 26.92 | **0.264** | 0.892 |
| `few_fit_true`: with the true large photos | no | 30.54 | 0.057 | 29.10 | 0.230 | 0.969 |

## What it shows

- **Most of the blur was never in the photos.** A splat that is fitted at 256 pixels only learns to look right at 256 pixels. Seen larger, its edges are thin or frayed. Drawing it large while fitting costs no AI and adds 9 dB on the body and 6 dB on the face. Many small photos from different places also hold more detail together than each one alone.
- **SplatSuRe is the best AI method here, but its AI does little.** Its own program without the enlarged photos is as good on the body, and a little less good on the face. In six photos that were checked, it asked for AI on 2 to 17 % of the man.
- **Choosing where to trust the AI keeps the result exact.** With SeedVR2 everywhere, the face looks sharper (LPIPS 0.190, not 0.210), but PSNR falls by 0.3 to 0.7 dB. With SwinIR everywhere, the body gets softer.
- **SRGS is good on the face**, and no better than drawing large on the body. Its published code never checks the original photos.
- **Refitting an existing splat is worse than starting again**, even with the true large photos. It inherits the frayed shape. So if you have the original photos, fit a new splat. The other tests in this repository are for when you do not.
- **SeedVR2 looks sharpest and is the least exact.** With few photos it paints wrinkles that he does not have, and he looks less like himself. SwinIR is safer, and gains a little when photos are few.
- `ceiling` has the best LPIPS and SSIM, but not the best PSNR. It has fewer steps and Gaussians than most others, so it is no strict upper limit.

## What did not help

- **More steps for the refit.** 30,000 steps instead of 6,000 for `refit_swinir`: body LPIPS 0.105 instead of 0.085. Before that, the number of Gaussians ran out of control. `refine_splat.py` now stops adding them after 3,000 steps.
- **The perceptual part of the refit**, when there are many photos. Without it (`--perceptual-weight 0`), `refit_swinir` improves in LPIPS to 0.066 on the body and 0.278 on the face.

## Watch how the photos were reduced

The first run was stopped: SwinIR drew thin dark lines around the man. It learned from photos that were reduced with bicubic interpolation, and these had been reduced by averaging. `tools/photo_set.py` now uses bicubic. A real camera does neither, so SwinIR can do worse on real small photos than here.

## Cost

With one or two other jobs on the card: 4 minutes for `low`, about 9 for `low_large_long`, 10 for `fit_swinir`, 22 for `fit_swinir_long`, 41 for SRGS, and 20 to 35 for each SplatSuRe run plus 10 for its first splat. SwinIR took 1.5 minutes for 120 photos, SeedVR2 5 to 7 minutes and 8 GB. Nothing needed more than 16 GB together.

SRGS and SplatSuRe may only be used for non-commercial research. `tools/fit_splat.py` does not use their code.

## Limits

One computer-generated man, even light, exact cameras, and one run of each. Differences of 0.01 in LPIPS or 0.3 dB mean little. Real photos have noise, blur, small camera errors and people who move, which all make it harder to combine photos. Not yet tried.

`experiments/rocketbox_photos.sh` runs all of this, about 4 hours.
