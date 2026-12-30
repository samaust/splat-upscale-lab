"""Sharpen blurry side views of a person with an image editing model and one sharp photo.

    work/side_views/venv/bin/python methods/side_views/sharpen.py VIEWS PHOTO OUT_DIR --model qwen

VIEWS is a folder made by tools/side_views.py. Writes OUT_DIR/<view>_<seed>.png, several tries per
view: tools/pick_views.py keeps the best one.

--start sets how much of the blurry view the model may replace. At 1 it paints from scratch and is only
shown the view, so it may turn the head. Below 1 it paints over the view itself, which holds the pose but
tends to stay blurry. With the prompt below, the large model holds the pose at 1.
"""
import argparse
from pathlib import Path

from PIL import Image

PROMPT = (
    "Image 1 is a blurry photo of the same person as in image 2. Make image 1 sharp and detailed, like a real "
    "photograph in perfect focus. Take the face, eyes, eyebrows, mouth, skin and hair from image 2: it must clearly be "
    "the same person, of the same age. The head stays turned to the side exactly as in image 1, and the eyes look the "
    "same way as the head, not at the camera. Keep everything else from image 1: the camera angle, the position and size "
    "in the picture, the outline, the clothes, the lighting and the plain white background."
)
# The revisions are pinned, so that a later update cannot change the results.
MODELS = {
    "klein": ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294", "Flux2KleinPipeline",
              {"num_inference_steps": 4, "guidance_scale": 1.0}),
    "qwen": ("Qwen/Qwen-Image-Edit-2511", "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9", "QwenImageEditPlusPipeline",
             {"num_inference_steps": 20, "true_cfg_scale": 4.0, "negative_prompt": " ", "guidance_scale": 1.0}),
}


def on_white(path, size):
    picture = Image.open(path).convert("RGBA")
    white = Image.new("RGBA", picture.size, "white")
    return Image.alpha_composite(white, picture).convert("RGB").resize((size, size), Image.LANCZOS)


def read_prompts(pipeline, source, prompts, pictures):
    """Turn the prompts and pictures into the numbers the Qwen painter needs, then free the memory.

    The part that reads and the part that paints do not fit together in 48 GB.
    """
    import torch

    reader = pipeline.from_pretrained(**source, transformer=None, vae=None, device_map="cuda")
    small = [[p.resize((384, 384), Image.LANCZOS) for p in pair] for pair in pictures]
    with torch.no_grad():
        read = [[reader.encode_prompt(prompt, image=pair)[0] for prompt in prompts] for pair in small]
    del reader
    torch.cuda.empty_cache()
    return read


def paint_over(pipe, view, start, steps, generator):
    """Settings that make a pipeline begin from the view under some noise, instead of from noise alone."""
    import numpy as np
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler

    # The noise levels below are final: the pipeline must not reshape them.
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        pipe.scheduler.config, use_dynamic_shifting=False, shift=1.0, shift_terminal=None)
    even = np.linspace(1, 1 / steps, steps)
    levels = start * 3 * even / (1 + 2 * even)  # more steps at high noise, where the picture is decided
    pixels = pipe.image_processor.preprocess(view, height=view.height, width=view.width)
    pixels = pixels.to("cuda", torch.bfloat16)
    qwen = hasattr(pipe, "latent_channels")
    with torch.no_grad():
        clean = pipe._encode_vae_image(pixels.unsqueeze(2) if qwen else pixels, generator)
    noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(clean)
    latents = (1 - start) * clean + start * noise
    if qwen:
        latents = pipe._pack_latents(latents, 1, latents.shape[1], *latents.shape[-2:])
    return {"latents": latents, "sigmas": levels.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("views")
    parser.add_argument("photo")
    parser.add_argument("out_dir")
    parser.add_argument("--model", choices=MODELS, default="qwen")
    parser.add_argument("--seeds", type=int, default=2, help="tries per view")
    parser.add_argument("--first-seed", type=int, default=0, help="for other tries than last time")
    parser.add_argument("--steps", type=int, help="denoising steps, instead of the model's usual number")
    parser.add_argument("--start", type=float, default=1.0, help="0 to 1; see above")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    import diffusers
    import torch

    name, revision, pipeline, settings = MODELS[args.model]
    source = {"pretrained_model_name_or_path": name, "revision": revision, "torch_dtype": torch.bfloat16}
    settings = {**settings, **({"num_inference_steps": args.steps} if args.steps else {})}
    pipeline = getattr(diffusers, pipeline)
    paths = sorted((Path(args.views) / "frames").glob("*.png"))
    photo = on_white(args.photo, args.size)
    pictures = [[on_white(path, args.size), photo] for path in paths]
    if args.model == "qwen":
        read = read_prompts(pipeline, source, (args.prompt, settings.pop("negative_prompt")), pictures)
        prompts = [{"prompt_embeds": wanted, "negative_prompt_embeds": unwanted} for wanted, unwanted in read]
        pipe = pipeline.from_pretrained(**source, text_encoder=None, device_map="cuda")
        pipe.vae.enable_tiling()
    else:
        prompts = [{"prompt": args.prompt}] * len(paths)
        pipe = pipeline.from_pretrained(**source, device_map="cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, pair, prompt in zip(paths, pictures, prompts):
        for seed in range(args.seeds):
            generator = torch.Generator("cpu").manual_seed(args.first_seed + seed)
            extra = paint_over(pipe, pair[0], args.start, settings["num_inference_steps"], generator) if args.start < 1 else {}
            picture = pipe(image=pair, height=args.size, width=args.size, generator=generator, **prompt, **settings,
                           **extra).images[0]
            picture.save(out_dir / f"{path.stem}_{seed}.png")
            print(f"{path.stem} try {seed}", flush=True)
    print(f"Most GPU memory used: {torch.cuda.max_memory_allocated() / 2**30:.0f} GB")


if __name__ == "__main__":
    main()
