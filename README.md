# splat-upscale-lab

Trying various techniques for upscaling 3D Gaussian splats, and comparing them on the same inputs.

| Method | Works from | Status |
| --- | --- | --- |
| [AnchorSplat](methods/anchorsplat) | the splat alone | Works, published scores reproduced |
| [Video upscaling](methods/video_upscale), the SuperGaussian recipe with SeedVR2 | the splat alone | Works best from the splat alone: sharper face and body, but the likeness stays low |
| [Real close-ups](experiments/rocketbox_closeups.sh): refit to a few sharp photos of the face | the splat and 1 to 8 photos | **Best face of all** from 3 photos, but can damage the back of the head |
| [AI-sharpened side views](methods/side_views): replaces missing close-ups | the splat and 1 photo | Works best from 1 photo: clean from every side, slightly younger face |
| [Whole video](tools/fit_video.py) of the person turning around | a rough splat and the video | Works best when there is a video: faithful from all sides |
| [One AI orbit and four clips over and under](methods/multi_orbit) | 1 to 4 pictures | Works: complete from above, but the face stays soft. With a video, it adds the top that the video does not show |
| [EDGAR](methods/edgar): repairs views from all around the front | the splat and 1 photo | Works: the sides are clean and the person stays the same, softer than Qwen's |
| [SplatSuRe](methods/splatsure): AI detail only where no nearer photo exists | the original photos | Works: the best body. With close-ups among the photos, almost as good without its AI |
| [SRGS](methods/srgs): enlarges every photo, the simplest of its kind | the original photos | Works: sharper face than without AI, but a weaker likeness, and the body is no better |
| [Drawing large while fitting](experiments/results/rocketbox_photos.md), without AI | the original photos | Works: close to the AI methods with 120 photos, in 9 minutes |

**Which one to use** is in [the scoreboard](experiments/results/scoreboard.md): every method on four characters, twice. With three photos, `--body` adds the body of SeedVR2 to the face of the photos, tested on [four real people](experiments/results/real_scans.md).

![The four faces of the scoreboard from the side](experiments/results/scoreboard.jpg)

**If you have the photos that the splat was made from, use them:** fit a new splat with `tools/fit_splat.py --draw-size` ([command and results](experiments/results/rocketbox_photos.md)). In the test that did far more than AnchorSplat, which has only the splat. The rest is for when they are gone, or show too little.

Results on a low-resolution splat of a person: [AnchorSplat](experiments/results/rocketbox.md), [video upscaling](experiments/results/rocketbox_video.md), [real close-ups](experiments/results/rocketbox_closeups.md), [one photo with AI side views](experiments/results/rocketbox_single_photo.md), [one photo with EDGAR](experiments/results/rocketbox_edgar.md), [ordinary photos with unknown cameras](experiments/results/rocketbox_snapshots.md).

On a real person: [sharpened with a few frames of a video](experiments/results/real_person.md), and [fitted to the whole video](experiments/results/turning_video.md), which is the best result so far at eye level. [With a top from AI clips](experiments/results/real_person_orbits.md) it also looks right from above, and for [someone who is visible from head to toe](experiments/results/full_body.md) also from below. If the face is small in the video, [enlarging the heads first](experiments/results/sharper_face.md) makes it sharper. [How many camera heights a head needs](experiments/results/camera_heights.md): one is not enough for the view from above. [A rising camera](experiments/results/rising_camera.md) solves that, so far on a made-up video.

From four pictures and AI clips: [one orbit and four clips over and under](experiments/results/rocketbox_orbits.md).

## Next steps

1. **Real texture on skin and cloth.** On [four real people](experiments/results/real_scans.md) no method brings back pores or the weave of cloth. The refit starts with Gaussians too coarse to show them. A layer of small ones [brings the pores back](experiments/results/fine_texture.md), but a few pixels out of place between the photos. The layer now starts where the photos show the same pores, which helps on a small example and needs a run on a GPU. Cloth stays smooth, because SeedVR2 smooths its weave away. That needs sharp photos of the clothes as well.
2. **One command** that takes a splat, and a photo or video if there is one, and picks the method that did best in the scoreboard.
3. **Arms that move.** Sleeves and hands stay blurred in a [fit to a video](experiments/results/sharper_face.md), because only the body and the head can move. More sharpness for the whole person needs arms that can move too.
4. **A splat made by AI as the start** of the scoreboard. So far it is one fitted to small photos.

To watch, as their code is not out yet: [SuperHead](https://github.com/humansensinglab/super-head) and [ConFi-GS](https://arxiv.org/abs/2605.24964).

## How it is organised

Each method has its own folder and its own environment, because their Python and PyTorch versions conflict. The scripts download the original projects at a pinned version instead of copying their code here. Each project keeps its own license.

## Test data

[Rocketbox](data/rocketbox): a computer-generated person rendered from known cameras, so results can be measured against the truth.

[Scans of real people](data/scans): the same with four detailed scans from [HSRD-100](https://huggingface.co/datasets/digitalrealitylab/HSRD-100) (Digital Reality Lab, CC BY 4.0).

A video of a real person who turns around works too: `experiments/real_person.sh video.mp4 some_name` makes a splat from one frame ([how](methods/orbit_splat)), sharpens it with others, and scores it with the rest. `experiments/real_person_video.sh video.mp4 some_name` then fits the splat to the whole turn. That is much better from the side and behind. `experiments/real_person_orbits.sh video.mp4 some_name "man in a white shirt"` also lets AI invent the top of the head and the shoulders ([results](experiments/results/real_person_orbits.md)). With `LOWEST=-60` it keeps the view from below as well, if the feet are visible ([results](experiments/results/full_body.md)). After either of the two, `PLAIN=1 experiments/sharper_face.sh video.mp4 some_name` sharpens a face that is small in the video, once with AI and once without ([results](experiments/results/sharper_face.md)). `FINER=4` draws the splat finer than the video while fitting. That is the most exact way for a small video, and needs no AI. Set `KEEP` to about ten frame numbers for scoring that suit your video. `methods/orbit_splat/remove_background.py` puts the person of any video in front of a plain colour.

The camera may also move, for example from the height of the face to above the head while the person turns twice: put `MOVING=1` before that command, or use `tools/fit_video.py --moving-camera`. On a made-up video this repairs the view from above and also improves the other sides ([results](experiments/results/rising_camera.md)). It has not been tried on a real one.

[Multiface](data/multiface): a real head filmed by about 147 cameras at once, at many heights. `experiments/camera_heights.sh` uses it to measure how much more heights help ([results](experiments/results/camera_heights.md)).

## Sharpen a face

`tools/sharpen_face.py` works from ordinary photos of the person. It works out where each was taken from. If the sides are missing, AI can make them. There are five ways, from the same splat:

| Way | Likeness ↑ | Face LPIPS ↓ | From the side | Time on an A40 | GPU memory |
| --- | ---: | ---: | --- | ---: | ---: |
| [1 photo](#1-photo) | 0.83 | 0.315 | streaks on the cheek, ear and collar | 3 min | 3 GB |
| [1 photo + EDGAR](#1-photo--edgar) | 0.86 | 0.306 | clean, a bit soft | about 6 min | 16 GB |
| [1 photo + Qwen](#1-photo--qwen) | 0.86 | 0.282 | sharpest from 1 photo, small tears at the collar and nose | 14 min | 41 GB |
| [1 photo + Qwen + EDGAR](#1-photo--qwen--edgar) | 0.87 | 0.301 | cleanest from 1 photo, slightly soft | about 18 min | 41 GB |
| [3 real photos](#3-real-photos) | **0.95** | **0.240** | **best** | 3 min | 3 GB |

Take 3 real photos if you can. With only one, take Qwen, or EDGAR if the GPU is too small for it. **On [a real man](experiments/results/real_person_one_photo.md)**, the AI made one photo cleaner but not more like him, because it can only guess his sides. With 3 real photos, EDGAR did help there ([command](#3-real-photos--edgar)). With a video, [fit the whole video](#test-data) instead. The scores are averages over [four computer-generated people](experiments/results/scoreboard.md) and two runs, from photos whose cameras were known exactly. A likeness of 1 is the true face, and equal runs differ by about 0.01 to 0.02. The picture is from [an earlier test](experiments/results/rocketbox_edgar.md).

![Five ways to sharpen a face](experiments/results/rocketbox_edgar.jpg)

### Before you start

You need the splat (`person.ply`), and a photo from the front (`front.jpg`). The setup needs Linux, an NVIDIA GPU, the CUDA 11.8 toolkit and [uv](https://docs.astral.sh/uv/). Make the splat finer first, as all five were tested that way:

```bash
tools/setup.sh
methods/anchorsplat/setup.sh
methods/anchorsplat/upscale.sh person.ply finer.ply
source work/tools-venv/bin/activate
```

Photos should show the face with the same expression as the splat, turned at most about 50 degrees from the front, without glasses or hair that the splat does not have.

### 1 photo

No AI. Good if the splat is only seen from within about 30 degrees of the photo.

```bash
python tools/sharpen_face.py finer.ply one_photo.ply --photos front.jpg --side-views real --original person.ply
```

### 1 photo + EDGAR

[EDGAR](methods/edgar) repairs the sides that the photo leaves streaky, in 26 views. Only for non-commercial use.

```bash
methods/edgar/setup.sh  # once
python tools/sharpen_face.py finer.ply edgar.ply --photos front.jpg --model edgar --original person.ply
```

### 1 photo + Qwen

[Qwen-Image-Edit](methods/side_views) paints two sharp side views.

```bash
methods/side_views/setup.sh  # once
python tools/sharpen_face.py finer.ply qwen.ply --photos front.jpg --model qwen --original person.ply
```

### 1 photo + Qwen + EDGAR

First Qwen, then EDGAR repairs what Qwen leaves. It needs both setups above. Only for non-commercial use.

```bash
python tools/sharpen_face.py finer.ply qwen.ply --photos front.jpg --model qwen --original person.ply
python tools/sharpen_face.py finer.ply qwen_edgar.ply --photos front.jpg --model edgar --views-from qwen.ply --original person.ply
```

The second command starts from `finer.ply` again on purpose, and takes only the views from `qwen.ply`.

### 3 real photos

No AI. One from the front, and one from about 45 degrees to each side.

```bash
python tools/sharpen_face.py finer.ply three_photos.ply --photos front.jpg left.jpg right.jpg --original person.ply
```

With `--finer 3`, a layer of small Gaussians is first laid on the head, one for every 3 by 3 pixels of the photos. It [brings back pores, stubble and knitting](experiments/results/fine_texture.md), which the splat's own Gaussians are too coarse for. The layer is moved to the depth where the photos show the same pores. In the test, still without that, the detail was a few pixels out of place between the photos. The file gets about three times as large:

```bash
python tools/sharpen_face.py finer.ply pores.ply --photos front.jpg left.jpg right.jpg --original person.ply --finer 3 --steps 2400
```

### 3 real photos + EDGAR

If the photos leave tears or double edges, which happens when the splat's shape is not quite right. EDGAR repairs them. If they do not, it only makes the face softer. Only for non-commercial use.

```bash
python tools/sharpen_face.py finer.ply three_edgar.ply --photos front.jpg left.jpg right.jpg --side-views ai --model edgar --original person.ply
```

### Check the result

Next to `output.ply`, the folder `output_work` has two pictures that are worth a look before you use the splat:

- `placed/check.jpg`: each photo must line up with the splat.
- `chosen/tries.jpg`: the AI views, which are a guess. A scar or a haircut that the photo does not show cannot come back.

### Other ways

```bash
# Two real photos: AI makes only the missing side
python tools/sharpen_face.py finer.ply two_photos.ply --photos front.jpg left.jpg --side-views ai --turn 45 0

# Frames of a video: more than three help
python tools/pick_frames.py video.mp4 frames --turns 0 -40 40 -13 13 -26 26 -50 50
python tools/sharpen_face.py finer.ply frames.ply --photos frames/*.png --same-zoom --max-error 0.05
```

### Options

| Option | Use |
| --- | --- |
| `--photos` | The photos, front one first. Or one folder of pictures with known cameras, with `--use 0 1 2` to choose some |
| `--fov DEGREES` | Width of view of the photos, if it is not in their EXIF data. Otherwise it is estimated |
| `--ignore-exif` | For photos that were cropped after they were taken |
| `--same-zoom` | For photos from one camera at one zoom, like frames of a video. One zoom for all is much more certain |
| `--max-error 0.02` | Refuse photos that match the splat worse than this part of the face's height |
| `--side-views real`, `ai` or `auto` | Only the photos, or AI views as well. `auto` uses AI when there is one photo |
| `--turn DEGREES TILT` | An AI view to add, measured from the first photo. Repeat for more |
| `--model qwen`, `klein` or `edgar` | Which AI makes the views |
| `--tries 4` | More tries per AI view, about 2.5 minutes each with `qwen` |
| `--views-from SPLAT` | Draw the views for the AI from another splat in the same place, for example the result of another way |
| `--reuse-views` | Refit again without making the AI views again |
| `--body other.ply` | Take everything but the head from another splat of the same person, for example from SeedVR2. On [four real people](experiments/results/real_scans.md) that kept the face and made the body a little better |
| `--original low.ply` | The splat from before upscaling, which the body must still match |

`--help` lists the rest.

## Run the experiment

On a Linux machine with an NVIDIA GPU, the CUDA 11.8 toolkit and [uv](https://docs.astral.sh/uv/):

```bash
tools/setup.sh
methods/anchorsplat/setup.sh
experiments/rocketbox.sh Male_Adult_13
```

This takes about 15 minutes after the installs, on an RTX A5000.

## The scoreboard

`experiments/scoreboard.sh` makes one table of every method that can be scored against the truth ([results](experiments/results/scoreboard.md)). Four characters take about 10 hours on an A40.

- **Four characters:** Male_Adult_13 and Female_Adult_01, on whom the methods were set up, and Male_Adult_12 and Female_Adult_15, whom none of them has seen.
- **The same start for all:** 120 photos of the whole person, reduced to 256 pixels, and a splat fitted to them. Some methods get one or three sharp photos of the face as well, and the table says so.
- **Two runs of everything**, from the first splat on, each with its own random numbers. Earlier repeats here used the same ones, so they showed too little of what is chance.
- **The rule is fixed beforehand:** the best average wins, for likeness, face LPIPS and body LPIPS. Another method is clearly behind only if its best run is worse than the winner's worst run for every character.

It needs `tools/setup.sh` and the setups of `anchorsplat`, `video_upscale`, `side_views`, `edgar`, `srgs` and `splatsure`, and a GPU with 48 GB. With `PARTS`, several parts can run side by side, and `ONLY` limits it to some splats. `RUNS=1 experiments/scoreboard.sh Male_Adult_12` makes only a part of it. The part `combined` came later, and has [results on real people](experiments/results/real_scans.md) only. It joins the head of three photos with the body of SeedVR2, and needs only 24 GB, `anchorsplat` and `video_upscale`:

```bash
ONLY="low anchorsplat seedvr2 photos3 photos3_body seedvr2_photos3" PARTS="prepare start splat photo combined score" experiments/scoreboard.sh
```

The same six splats for [four scans of real people](data/scans), with true pictures of 2048 pixels and a start from photos of 512. It took 2.8 hours on an A40 ([results](experiments/results/real_scans.md)):

```bash
experiments/real_scans.sh
```

To see what smaller Gaussians bring for pores and cloth, compare two methods with and without them ([results](experiments/results/fine_texture.md)):

```bash
ONLY="low anchorsplat seedvr2 photos3_body seedvr2_finer photos3_body_finer" experiments/real_scans.sh
```

The table is written to `outputs/scoreboard/scoreboard.md` (for the scans to `outputs/real_scans-2048/scoreboard.md`), and `tools/scoreboard.py` makes it again from the scores.

All photos are taken from the same distance here. SplatSuRe is made for photos from different distances, so see [its own test](experiments/results/rocketbox_photos.md) as well.

## Tools

| Script | Use |
| --- | --- |
| `tools/splat_stats.py` | Gaussian count, size and opacity of one or more `.ply` files (no GPU needed) |
| `tools/fit_splat.py` | Fit a splat to photos with known cameras: at their size, drawn larger for more detail, or with enlarged photos |
| `tools/photo_set.py` | Reduce photos and write them in the formats that upscalers and 3DGS programs read |
| `tools/compare_splats.py` | Score splats against true renders, with side-by-side pictures |
| `tools/turntable.py` | Side-by-side turntable video |
| `tools/adjust_splat.py` | Fill gaps or remove faint Gaussians, without AI |
| `tools/orbit_frames.py` | Film a splat from circling cameras |
| `tools/sharpen_face.py` | Sharpen a face from real photos, or from one photo and AI side views |
| `tools/locate_photos.py` | Work out where photos of a person were taken from, relative to a splat |
| `tools/pick_frames.py` | Take photos of a turning person out of a video |
| `tools/video_frames.py` | Take sharp frames all along a video |
| `tools/fit_video.py` | Fit a splat to a video of a person who turns around, with a fixed camera or one that moves |
| `tools/score_video.py` | Compare splats with frames of that video that were kept out, also from the side and behind |
| `tools/turn_splat.py` | Turn a splat so that Z is up, and give it a real size |
| `tools/score_photos.py` | Compare splats of a real person with photos that were kept out |
| `tools/refine_splat.py` | Refit a splat to enlarged frames of itself, or to real close-ups |
| `tools/side_views.py` | Draw a splat from beside a photo's camera |
| `tools/pick_views.py` | Clean up AI-sharpened views and keep the most faithful ones |
| `tools/likeness.py` | Score how much a person still looks like themselves |
| `tools/scoreboard.py` | One table from the scores of several characters and runs, and which method wins reliably |
| `tools/with_seed.py` | Run another project's script with other random numbers |

## Tests

```bash
pip install numpy plyfile pytest
pytest
```

With `torch` and `gsplat` installed, this also fits and scores a tiny splat on the CPU, in about a minute.
