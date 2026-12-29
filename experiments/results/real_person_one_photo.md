# The five ways to sharpen a face, on a real person

2026-12-29, one A40, `experiments/real_person_one_photo.sh`, with [the video of the first real person](real_person.md). On [computer-generated people](rocketbox_edgar.md) EDGAR cleaned up the sides of a face and the person stayed the same. Does that hold for a real one?

One front frame became the splat, by way of an [AI orbit](../../methods/orbit_splat), and the same frame is the one photo. So everything beside and behind him is invented. The rest of the video is the truth. There are no pictures of him here.

## Scores

Left: five photos turned up to 33 degrees. Right: eleven other frames from all around, for which each splat is put into the best position first.

| Splat | Likeness ↑ | Face LPIPS ↓ | Likeness ↑ | PSNR front ↑ | Side | Back | LPIPS front ↓ | Side | Back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `splat`: from the orbit | 0.854 | 0.270 | 0.847 | 22.9 | 19.9 | 21.6 | 0.117 | 0.175 | 0.164 |
| `anchorsplat` | 0.807 | 0.307 | 0.800 | 21.9 | 20.1 | 21.1 | 0.141 | 0.187 | 0.179 |
| 1 photo | **0.854** | 0.256 | **0.883** | 22.8 | 20.2 | 21.2 | 0.123 | 0.193 | 0.185 |
| 1 photo + EDGAR | 0.836 | 0.232 | 0.857 | 22.8 | 20.2 | 21.1 | 0.112 | 0.183 | 0.172 |
| 1 photo + EDGAR, without AnchorSplat | 0.809 | 0.241 | 0.838 | 22.9 | 20.2 | 21.2 | 0.114 | 0.187 | 0.167 |
| 1 photo + Qwen | 0.827 | 0.234 | 0.841 | 22.5 | 20.1 | 21.2 | **0.108** | 0.177 | 0.168 |
| 1 photo + Qwen + EDGAR | 0.806 | **0.228** | 0.826 | 22.7 | 20.1 | 21.1 | 0.109 | 0.179 | 0.172 |
| 3 real photos | 0.894 | 0.202 | 0.896 | 24.6 | 20.6 | 21.8 | 0.097 | 0.175 | 0.166 |
| 3 real photos + EDGAR | 0.911 | 0.193 | 0.909 | 24.8 | 20.6 | 21.7 | 0.093 | 0.164 | 0.166 |
| [the whole video](turning_video.md) | 0.941 | 0.196 | 0.950 | 29.4 | 30.3 | 28.8 | 0.053 | 0.061 | 0.069 |

Bold marks the best result from one photo. Another real photo of him scores 0.937 on the left.

## What it shows

- **From one photo, AI makes him cleaner, not truer.** EDGAR removes the double brows, smeared eyes and streaks of the start splat, and looks the cleanest from every side. But its likeness is no better than with the photo alone, and Qwen's is no better either. Neither can know what the sides of his face look like, and the start splat has them wrong: his nose and hair in profile are another man's.
- **That is the difference from the computer-generated people.** Their start splats were blurry, but made from pictures from all around, so the shape was right.
- **With three real photos, EDGAR helps.** They leave a doubled nose in profile and a white tear below the chin, because they do not quite fit the invented shape. EDGAR repairs both, and gets the best scores of everything except the video. On the computer-generated man, whose three photos fitted well, there was nothing to repair and it only made him softer.
- **Nothing replaces real views.** With the whole video, the sides are 10 dB better.
- **Do not leave out AnchorSplat.** EDGAR on the orbit splat gives a different-looking man.

So for a real person: three photos + EDGAR if there are three, the whole video if there is one. With one photo, EDGAR gives the cleanest picture and the photo alone the most faithful one.

## Limits

One man, and each version made once. On the computer-generated man, equal runs differed by up to 0.02 in likeness, so the differences between the ways with one photo, and the gain from EDGAR with three, may partly be chance. The camera's distance was found to be 15.5 m here and 2.8 m in the [first test](real_person.md): with a zoom that is not known, a face alone does not tell. All versions share the same cameras, so they can be compared with each other, but not with that page.

`three_edgar` was added after the other versions, with the same settings. The single EDGAR command took 8 minutes on this splat, which has 5 million Gaussians after AnchorSplat.
