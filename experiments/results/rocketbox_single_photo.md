# One photo and two AI-sharpened side views on Male_Adult_13

2026-12-25, one A40. Only the front photo is real. The two side views are drawings of the AnchorSplat result, sharpened by an image editing model that also sees the photo. Same scoring views as [the close-up test](rocketbox_closeups.md); `anchorsplat`, `front` and `real` repeat its `anchorsplat`, `anchor_1_slow` and `anchor_3_slow` on a new machine.

| Splat | Real photos | AI views | Body PSNR ↑ | Face PSNR ↑ | Face SSIM ↑ | Face LPIPS ↓ | Likeness ↑ | Front | 30° | 60° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anchorsplat`: starting point | 0 | 0 | 32.34 | 23.10 | 0.830 | 0.376 | 0.828 | 0.829 | 0.828 | 0.863 |
| `front` | 1 | 0 | 31.14 | 23.80 | 0.807 | 0.324 | 0.896 | 0.926 | 0.881 | 0.810 |
| `qwen_1`: painted from scratch | 1 | 2 | 31.48 | 23.59 | 0.823 | 0.299 | 0.895 | 0.903 | 0.891 | 0.820 |
| `qwen_0.9`: painted over the blurry view | 1 | 2 | 31.80 | 24.15 | 0.834 | 0.342 | 0.885 | 0.904 | 0.875 | 0.852 |
| `real` | 3 | 0 | 31.07 | 25.57 | 0.848 | 0.258 | 0.954 | 0.960 | 0.951 | 0.931 |

All refits use `--shape-rate 0.1`.

![Faces](rocketbox_single_photo_face.jpg)

"+ 1 photo" is `front`, "+ 1 photo + AI sides" is `qwen_1`, and "+ 3 real photos" is `real`.

## What it shows

- **The AI side views repair the sides.** With the front photo alone, the cheek, ear and collar are streaked and torn from 30 degrees on. With the two extra views they are clean from every scored angle, apart from a few white specks on the neck that the real photos leave too.
- **They do not make him more recognisable.** The likeness score is the same as with one photo, and well below three real ones. The AI makes the skin smoother and the man slightly younger, and the front loses a little to agree with it.
- **Likeness and looks disagree here.** The face recognition model hardly minds streaks, so look at the pictures as well.
- **Likeness differences of about 0.03 mean little.** `front` scored 0.915 in the close-up test and 0.896 here, with the same settings. Two more refits, giving the real photo 60% and 80% of the photos' share instead of a third, scored 0.865 and 0.874. That was no improvement, so the option was removed again.

## The sharpened views

![Tries](rocketbox_single_photo_views.jpg)

From left to right: the drawing of the splat, two tries by Qwen-Image-Edit-2511, the truth.

| Model and setting | Shift needed to line up | Result |
| --- | ---: | --- |
| Qwen, first prompt | 89 and 6 px | one view turned towards the camera |
| **Qwen, prompt says not to look at the camera** | **2 to 5 px** | **all four tries sharp, with the right pose** |
| Qwen, painting over the blurry view at 0.9 | 0 to 2 px | exact pose, but some tries stay partly blurry |
| Qwen, first prompt, starting from the `front` splat | 73 and 6 px | streaks gone, but a different, younger man |
| FLUX.2 klein 4B, first prompt | 25 to 160 px | sharp, but turned towards the camera |
| FLUX.2 klein 4B, new prompt | 7 to 105 px | the same |
| FLUX.2 klein 4B, painting over at 0.7 and 0.93 | 1 px | stays blurry |

Pictures are 1024 px wide. Qwen ran for 20 steps, about 2.5 minutes per picture.

The try that looks most like the front photo was not always the one closest to the truth, so picking by likeness is only a rough guide.

## Repeated with one command

`tools/sharpen_face.py` does all the steps. Both ways of using it, run from scratch on another A40, with its default settings plus `--original low.ply`:

| Command | Time | Face PSNR ↑ | Face LPIPS ↓ | Likeness ↑ | Front | 30° | 60° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| starting point (AnchorSplat) | | 22.86 | 0.375 | 0.861 | 0.881 | 0.851 | 0.857 |
| `--use 0 --distance 1.7`: one photo, AI sides | 14 min 28 s | 23.34 | 0.294 | 0.921 | 0.954 | 0.905 | 0.861 |
| `--use 0 1 2`: three photos | 2 min 43 s | 25.68 | 0.252 | 0.957 | 0.968 | 0.952 | 0.927 |

![Faces](sharpen_face.jpg)

All four AI tries kept the pose, with shifts of 3 to 11 px. The views were made at the default 45 degrees to each side of the photo, not at the places of the real side photos.

## Limits

One character, two tries per view, one refit per setting. The prompt was improved after seeing these same views, so another person may need more tries. The character is computer-generated and evenly lit, and the photo's camera is known exactly.
