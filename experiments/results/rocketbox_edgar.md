# EDGAR: one photo, and views repaired by AI

2026-12-29, one A40. [EDGAR](../../methods/edgar) repairs pictures of damaged Gaussian heads, with one photo of the person to go by. Can it make the sides of a face that a single photo does not show, without changing the person? Tested on two Rocketbox characters: Male_Adult_13, as before, and Female_Adult_01, who has a ponytail. Only the front photo is real. Every splat starts from the AnchorSplat result.

## It must be given the right damage

EDGAR's pictures alone, from the places of seven true close-ups of the man. The likeness is with the true picture, before and after the repair.

| Drawn from | Before | After | What EDGAR does |
| --- | ---: | ---: | --- |
| the blurry splat, gaps filled | 0.860 | 0.732 | very sharp, but a younger man |
| the AnchorSplat result | 0.854 | 0.849 | stays himself, but hardly gets sharper |
| **a refit to the one photo** | 0.829 | **0.859** | **removes the streaks at the sides, stays sharp, and is himself** |

The last one is better in all seven views. A splat that was refitted to one photo is sharp in front and torn at the sides, and that is the damage EDGAR was trained on. So `sharpen_face.py --model edgar` first refits to the photo alone, lets EDGAR repair 26 views of that, and refits again from the start to the photo and those views.

The pose held in every picture, with shifts of about 4 pixels of 1024 at most. The two ways of scaling the photo's colours (`--preprocessing`) and two tries made no real difference.

## The splats

Scored on 15 true views of the face that nothing was fitted to. `test` scores of the body are left out: PSNR differs by less than 1 dB.

| Man | Likeness ↑ | Front | 30° | 60° | Face PSNR ↑ | Face SSIM ↑ | Face LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anchorsplat`: starting point | 0.823 | 0.827 | 0.821 | 0.844 | 22.02 | 0.825 | 0.378 |
| `front`: 1 photo, two runs | 0.881, 0.902 | 0.910, 0.940 | 0.867, 0.884 | 0.815, 0.814 | 23.80, 23.83 | 0.806, 0.806 | 0.327, 0.327 |
| `edgar`: 1 photo + EDGAR, three runs | 0.916, 0.926, 0.910 | 0.945, 0.954, 0.953 | 0.901, 0.911, 0.888 | 0.863, 0.867, 0.822 | 24.38, 24.44, 24.34 | 0.835, 0.835, 0.835 | 0.319, 0.317, 0.316 |
| `qwen`: 1 photo + [2 views by Qwen](rocketbox_single_photo.md) | 0.907 | 0.930 | 0.895 | 0.842 | 22.96 | 0.818 | **0.295** |
| `both`: Qwen, then EDGAR | **0.926** | 0.963 | 0.908 | 0.848 | 23.36 | 0.829 | 0.323 |
| `real`: 3 photos, two runs | 0.951, 0.957 | 0.962, 0.967 | 0.945, 0.952 | 0.928, 0.928 | 25.53, 25.58 | 0.846, 0.846 | 0.257, 0.258 |
| `edgar_real`: 3 photos + EDGAR | 0.946 | 0.954 | 0.942 | 0.939 | 25.78 | 0.854 | 0.292 |

| Woman | Likeness ↑ | Front | 30° | 60° | Face PSNR ↑ | Face SSIM ↑ | Face LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anchorsplat`: starting point | 0.654 | 0.677 | 0.643 | 0.706 | 23.77 | 0.848 | 0.302 |
| `front`: 1 photo | 0.836 | 0.900 | 0.804 | 0.711 | 25.13 | 0.834 | 0.258 |
| `edgar`: 1 photo + EDGAR | 0.844 | 0.924 | 0.804 | 0.742 | **25.59** | **0.853** | 0.254 |
| `qwen`: 1 photo + 2 views by Qwen | 0.862 | 0.922 | 0.832 | 0.671 | 24.50 | 0.830 | **0.227** |
| `both`: Qwen, then EDGAR | **0.863** | 0.929 | 0.831 | 0.708 | 24.91 | 0.848 | 0.248 |
| `real`: 3 photos | 0.942 | 0.949 | 0.938 | 0.862 | 26.77 | 0.866 | 0.188 |

Bold marks the best result from one photo. Another person scores about 0.

![Faces](rocketbox_edgar.jpg)

## What it shows

- **EDGAR removes the damage at the sides, and the person stays.** Streaks on the cheek, ear and collar are gone or faint. PSNR rises by about 0.5 dB on both people, and the likeness does not fall. It rises on both (0.025 and 0.008), but two runs of `front` already differ by 0.021.
- **It is not better than Qwen, but different.** Qwen paints sharper views, which LPIPS rewards, but its shapes are less exact and leave small tears at the collar and the nose. EDGAR is more exact by 1.1 to 1.5 dB, and softer: its pictures have 512 pixels, against 1024. In likeness neither wins on both.
- **Qwen first, then EDGAR looks cleanest.** No tears and no streaks, with a likeness at least as good as each alone. It is a bit softer than Qwen.
- **Three real photos still win** by a wide margin, and EDGAR does not help them. It makes them softer.

## What did not help

On the man, all from one photo:

| Idea | Likeness | Face PSNR | Face LPIPS |
| --- | ---: | ---: | ---: |
| Repair the AnchorSplat result instead (`--views-from input`), two runs | 0.895, 0.892 | 22.62, 22.62 | 0.337, 0.336 |
| The same with `--shape-rate 0.1`, two runs | 0.909, 0.899 | 23.02, 23.00 | 0.327, 0.326 |
| Without AnchorSplat, from the blurry splat | 0.808 | 25.52 | 0.387 |
| Repair twice | 0.900 | 24.32 | 0.327 |
| Half of the refit for the photo, not a third | 0.910 | 24.41 | 0.310 |
| Go on from the refit to the photo, not from the start | 0.914 | 24.36 | 0.309 |

## Cost

After the first refit, making and using EDGAR's views took 3 min 45 s. The whole command should take about 6 minutes, against about 14 for Qwen, and three of these jobs side by side never showed more than 15 GB of GPU memory, where Qwen needs 41.

## Limits

Two computer-generated people with even light and a neutral face, and a photo whose camera is known exactly. Most versions were made once. Not yet tried on a photo of a real person. EDGAR is only for non-commercial use.

`experiments/rocketbox_edgar.sh` was tidied up after these runs: here `edgar` was made with separate commands twice and with the single command once.
