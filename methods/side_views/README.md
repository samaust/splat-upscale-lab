# AI-sharpened side views

For when there is only one good photo of the face. Real side photos work well ([results](../../experiments/results/rocketbox_closeups.md)), but one front photo leaves the sides wrong. This tries to replace the missing photos.

1. Draw the splat from the side. The picture is blurry, but its camera, outline and colours are right.
2. An image editing model sharpens it, with the real photo as the reference for the face.
3. Shift each try back onto the drawing, restore its broad colours, and keep the try that looks most like the photo.
4. Refit the splat to the real photo and the sharpened views together.

Asking a model for a new angle directly would be simpler, but nobody would know exactly where its camera is. In the close-up test, an error of 1 degree and 1 cm was enough to undo the gain.

## Models

| `--model` | Model | License | Download |
| --- | --- | --- | ---: |
| `klein` | [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Apache 2.0 | 16 GB |
| `qwen` | [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Apache 2.0 | 58 GB |

## Run it

```bash
tools/setup.sh
methods/side_views/setup.sh

source work/tools-venv/bin/activate
python tools/sharpen_face.py input.ply output.ply --photos front.jpg
```

This does all four steps. [The main README](../../README.md#sharpen-a-face) explains the options. To run the steps one by one, use `tools/side_views.py`, `methods/side_views/sharpen.py`, `tools/pick_views.py` and `tools/refine_splat.py`. `experiments/rocketbox_single_photo.sh` does that on a Rocketbox character and scores the result.

## Status

Works on an A40 with 48 GB (2026-12-25). [Results on Rocketbox](../../experiments/results/rocketbox_single_photo.md): one front photo plus two sharpened views gives a head that is clean from every side, which the photo alone does not. He looks slightly younger, and three real photos are still better.

`qwen` takes about 2.5 minutes per picture and uses 41 GB of GPU memory. Use it rather than `klein`, which is far quicker but turns the head towards the camera.

## Things to watch

- **Look at `output_work/chosen/tries.jpg`.** An editor likes to turn the head to match the photo. Such tries show up as a large shift and are left out, but a small turn can pass.
- **Start from the blurry splat, not from one refitted to the front photo.** Its streaks led the model to a different, younger man.
- The sides are still a guess. A scar or a haircut that the front photo does not show cannot come back.
- The two side views are made separately, so they may not agree with each other or with the photo.
- The photo's camera is worked out by `tools/locate_photos.py`. The test on Rocketbox used the true one.
