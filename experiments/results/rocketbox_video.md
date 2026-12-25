# Video upscaling on Male_Adult_13

2026-12-24, one A40. The low-resolution splat is filmed, the video enlarged by SeedVR2 3B, and the splat refitted to it. Same test as [the first experiment](rocketbox.md), which was repeated on this machine with nearly identical scores.

| Splat | Gaussians | Body PSNR ↑ | Body LPIPS ↓ | Face LPIPS ↓ | Likeness ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `low`: no change | 47,265 | 20.06 | 0.127 | 0.441 | 0.547 |
| `anchorsplat_20x` | 945,300 | **32.10** | 0.082 | 0.373 | **0.826** |
| `plain`: same recipe, enlarged without AI | 132,538 | 28.39 | 0.223 | 0.472 | 0.798 |
| `ai_stage1`: SeedVR2 on a full-body film | 216,589 | 31.42 | **0.080** | 0.354 | 0.731 |
| `ai_stage2`: then again on a head close-up | 464,538 | 27.75 | 0.097 | 0.359 | 0.701 |
| `both`: AnchorSplat first, then SeedVR2 | 420,233 | 25.66 | 0.100 | **0.349** | 0.683 |
| `ceiling`: fitted to full-size images | 67,156 | 39.09 | 0.020 | 0.300 | 0.937 |

Bold marks the best result, leaving out the ceiling. Likeness is a face recognition score (`tools/likeness.py`): the true face from another angle gives about 0.92, and a different man (Male_Adult_02) gives -0.09.

![Faces](rocketbox_video_face.jpg)

## What it shows

- **The AI makes the face crisp, but it is no longer quite him.** `ai_stage1` has clear eyes, mouth and skin, consistent from every side. It is also a younger, smoother man with bluer eyes, and its likeness is lower than AnchorSplat's blurry face.
- **The upscaler lowered likeness in every test.** It saw about 25 pixels of face, so everything finer is invented.
- **`ai_stage1` is the best looking result with far fewer Gaussians:** 217,000 against AnchorSplat's 945,000, with equal sharpness on the body.
- **The head close-up did not help.** It built on the invented face, and left a stray blob near the neck. `refine_splat.py --only-near` was added afterwards to keep a close-up from changing the rest. It is unit tested, but has not been used in a full run.
- **Combining both methods did not help.** SeedVR2's authors warn that it over-sharpens inputs that are already fairly clean, which fits what we saw.

## How the size of the film changes the face

Head close-ups of the AnchorSplat result, filmed at different sizes and enlarged. These scores come from the enlarged video itself, compared with the average of the true face, so do not compare them with the table above.

| Film to enlarged video | Model | Likeness before | Likeness after | Look |
| --- | --- | ---: | ---: | --- |
| 64 to 512 px | 3B | 0.596 | 0.520 | crisp eyes and mouth, different man |
| 96 to 768 px | 3B | 0.769 | 0.699 | in between |
| 96 to 768 px | 7B | 0.769 | 0.718 | in between |
| 128 to 1024 px | 3B | 0.831 | 0.773 | mostly still blurry |
| 256 to 1024 px | 3B | 0.845 | 0.808 | blurry |
| 256 to 1024 px | 7B | 0.845 | 0.817 | blurry |

There is no size that is both crisp and faithful. The larger 7B model is slightly more faithful.

## Limits

One character, one seed per setting, computer-generated face, and a recognition model trained on photos of real people.
