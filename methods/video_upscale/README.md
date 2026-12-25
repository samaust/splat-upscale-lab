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

The filming, refitting and scoring code is tested on the CPU. SeedVR2 and the full experiment have not run on a GPU yet.

## Things to watch

- The AI invents detail. It should look plausible, but it may not be this person's true face. `tools/likeness.py` measures that.
- `tools/orbit_frames.py` assumes that Z is up and that the subject faces -Y. Other directions work, but the video starts from another side.
