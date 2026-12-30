# Why pores and cloth stay smooth

The [test on real people](real_scans.md) ended with no method bringing back pores or the weave of cloth, although the photos show them. This looks for the reason on a small piece of one scan (HSR0042-Body-003 of HSRD-100, CC BY 4.0), without a GPU.

**The Gaussians are too coarse.** AnchorSplat leaves them about 2.3 mm apart on the face, which is 13 pixels of a photo at 2048. The refit adds more only where pictures disagree a lot, and pores are too faint for that: on the small piece it went from 203 to 205. Making it add more easily gave 319 and no more detail.

**Cutting them first helps.** A square of 96 pixels, about 17 mm of skin, was refitted to three photos (700 steps) and compared with three pictures from other angles. *Texture* is how well the fine detail matches the truth, from 0 to 1, and *amount* is how strong it is (1 = as strong as in the truth).

| Skin | Gaussians | PSNR ↑ | LPIPS ↓ | Texture ↑ | Amount |
| --- | ---: | ---: | ---: | ---: | ---: |
| Refit as before | 205 | 28.3 | 0.432 | 0.26 | 0.37 |
| Adds Gaussians ten times as easily | 319 | 28.6 | 0.441 | 0.21 | 0.34 |
| Cut to 4 pixels | 3,248 | 28.7 | 0.297 | 0.55 | 0.88 |
| and the uncut ones kept behind, as a lining | 3,451 | 31.2 | 0.255 | 0.66 | 0.87 |
| **and the pieces a little fainter** | 3,451 | **31.9** | 0.258 | **0.70** | 0.84 |
| Cut to 2 pixels, no lining | 25,984 | 29.2 | 0.235 | 0.57 | 1.00 |

| Knitted hat | Gaussians | PSNR ↑ | LPIPS ↓ | Texture ↑ | Amount |
| --- | ---: | ---: | ---: | ---: | ---: |
| Refit as before | 224 | 32.7 | 0.334 | 0.32 | 0.49 |
| **Cut to 4 pixels, lining, a little fainter** | 3,723 | 30.0 | 0.246 | **0.53** | 1.36 |

Without the lining, the background shines through small gaps when the camera moves. Shapes also change four times as fast as in the usual refit to three photos, which helped once the Gaussians were small.

On the hat the detail comes back too strong between the photos, so PSNR falls. Three photos say little about such deep stitches. The body is refitted to many more views, which should help.

`--finer 4` in `tools/sharpen_face.py` and `tools/refine_splat.py` does this. The figures come from a separate small script with the same steps, one run each, and not from the tools themselves. The settings were tuned on the same piece of skin that the table shows, so its figures flatter them. A whole head or body has not been tested. The SeedVR2 refit can only show texture that SeedVR2 draws, which need not be the true one.
