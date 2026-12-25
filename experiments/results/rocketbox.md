# Rocketbox experiment, Male_Adult_13

2026-12-24, one RTX A5000. Reproduce with `experiments/rocketbox.sh Male_Adult_13`.

A splat was fitted to 256 px images, upscaled, and compared with true 1024 px renders from cameras that were never used for fitting. `ceiling` is a splat fitted to the full 1024 px images.

| Splat | Gaussians | Body PSNR ↑ | Body SSIM ↑ | Body LPIPS ↓ | Face PSNR ↑ | Face SSIM ↑ | Face LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `low`: no change | 46,986 | 20.05 | 0.837 | 0.127 | 16.69 | 0.782 | 0.440 |
| `low_filled`: gaps filled, no AI | 46,986 | 29.48 | 0.930 | 0.185 | **24.33** | 0.823 | 0.462 |
| `anchorsplat_1x` | 46,986 | 30.24 | 0.941 | 0.122 | 24.04 | **0.829** | 0.442 |
| `anchorsplat_20x` | 939,720 | **31.99** | **0.949** | **0.082** | 22.27 | 0.826 | **0.375** |
| `20x_pruned`: without Gaussians under 5% opacity | 266,410 | 30.02 | 0.937 | 0.087 | 21.34 | 0.820 | 0.382 |
| `ceiling` | 66,647 | 39.16 | 0.984 | 0.021 | 24.11 | 0.850 | 0.299 |

Bold marks the best result, leaving out the ceiling.

![Face close-up](rocketbox_face.jpg)
![Full body](rocketbox_body.jpg)

## What it shows

- **Most of the PSNR gain is gap filling.** 3DGS renderers blur each Gaussian by a fraction of a pixel. A splat fitted to small images relies on that blur, so its Gaussians are too thin when drawn larger. Putting the blur back takes one line of maths and gives 9.4 of AnchorSplat 20x's 11.9 dB on the body.
- **AnchorSplat 20x adds real sharpness on top.** Its LPIPS, which tracks perceived sharpness, is less than half that of gap filling on the body.
- **It does not restore the face.** Edges get cleaner, but eyes and mouth stay blurred. The face is about 25 px tall in the 256 px images, so the detail is not in the input.
- **PSNR is a poor guide for the face.** It rewards blur: gap filling even beats the ceiling there. LPIPS and the pictures agree with each other.
- **20x is wasteful.** 72% of its Gaussians are under 5% opacity, but together they matter: removing them costs 2 dB. The ceiling is far better with 14 times fewer Gaussians.

## Tried without success

| Idea | Body PSNR | Face PSNR | Face LPIPS |
| --- | ---: | ---: | ---: |
| AnchorSplat 20x as is | 31.99 | 22.27 | 0.375 |
| Upscale the head separately, then join it to the body | 28.70 | 17.75 | 0.413 |
| Fill the gaps first, then upscale | 22.87 | 21.51 | 0.446 |

A likely reason for both is that the input no longer looks like the splats AnchorSplat was trained on.

## Limits

One character, one pose, fixed soft lighting, one run. The low-resolution splat comes from clean, evenly spread views, which is close to AnchorSplat's training data. A generated or captured splat has other defects.
