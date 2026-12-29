# Video upscaling

Upscales a splat by way of a video: film the splat, enlarge the video with an AI upscaler, then refit the splat to the enlarged frames. The original photos are not needed.

This is the recipe of [SuperGaussian](https://arxiv.org/abs/2406.00609) (ECCV 2024), written from the paper. None of the [original code](https://github.com/adobe-research/SuperGaussian) is used: its license only allows noncommercial research, and it only reads the authors' own test format.

## What differs from the paper

- **Upscaler:** [SeedVR2](https://arxiv.org/abs/2506.05301) 3B (Apache 2.0 weights), run with [this command-line tool](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) (Apache 2.0). The paper used VideoGigaGAN, which was never released.
- **Refitting:** the splat must also still match the original frames once its pictures are reduced again. This keeps colours, outline and shape from drifting.
- **Second stage for the head:** in a full-body picture the face is only about 25 pixels tall, too few for any upscaler. After the body is upscaled, the head is filmed close up and upscaled again.

## Run it

```bash
tools/setup.sh
methods/video_upscale/setup.sh

python tools/orbit_frames.py input.ply orbit                   # film it (256 px)
methods/video_upscale/upscale.sh orbit orbit_large             # enlarge the video (1024 px)
python tools/refine_splat.py input.ply output.ply orbit=orbit_large
```

Use the Python from `work/tools-venv`. `experiments/rocketbox_video.sh` runs both stages on a Rocketbox character.

## Status

Works on an A40 with CUDA 11.8 (2026-12-24). SeedVR2 3B takes about 3 minutes for 121 frames at 1024 px, and a refit takes another 3. [Results on Rocketbox](../../experiments/results/rocketbox_video.md): the sharpest looking face so far, but a less faithful one than AnchorSplat's.

It also enlarges the head in a small video of a real person: [scored against a 4K original](../../experiments/results/sharper_face.md), most of the detail that it adds is true.

## Things to watch

- **Film small.** SeedVR2 restores a small picture boldly, but leaves a large blurry one mostly blurry, and over-sharpens one that is already clean. 256 px for a full body worked best here.
- For a close-up, add `--only-near X Y Z RADIUS` when refitting, so the rest of the splat stays as it was.
- The AI invents detail. It should look plausible, but it may not be this person's true face. `tools/likeness.py` measures that.
- `tools/orbit_frames.py` assumes that Z is up and that the subject faces -Y. Other directions work, but the video starts from another side.
