"""Make a frozen 360 degree orbit from one picture, with MiniMax H3 and an orbit LoRA, in ComfyUI.

    python methods/orbit_splat/make_orbit.py orbit.png prompt.txt OUT_DIR [--seed 0]

orbit.png and prompt.txt (pablodawson.txt) come from orbit/first_frame.py of ActionMeshV2. ComfyUI must be
running. The nodes and settings are those of orbit_pablodawson.json in the same repository: the picture is the
first and the last frame, 73 frames, 28 steps. The frames are saved as PNG, without video compression.
"""
import argparse
import shutil
import time
from pathlib import Path

from comfy import SERVER, give_picture, node, run

LORA_PROMPT_START = "One frozen instant"


def workflow(picture, prompt, seed=0, size=768, frames=73, steps=28, name="orbit"):
    """The nodes, in the format of ComfyUI's /prompt address."""
    return {
        "picture": node("LoadImage", image=picture),
        "model": node("UNETLoader", unet_name="minimax_h3_fl2va_pruned_int8_convrot.safetensors", weight_dtype="default"),
        "lora": node("LoraLoaderModelOnly", model=["model", 0], lora_name="minimax_h3_flf2v_lora_v1.safetensors",
                     strength_model=1.0),
        "text": node("CLIPLoader", clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", type="minimax", device="default"),
        "vae": node("VAELoader", vae_name="minimax_h3_video_vae_int8_convrot.safetensors"),
        "ends": node("MiniMaxH3ImageToVideo", clip=["text", 0], vae=["vae", 0], prompt=prompt, width=size, height=size,
                     length=frames, first_frame=["picture", 0], last_frame=["picture", 0]),
        "guider": node("BasicGuider", model=["lora", 0], conditioning=["ends", 0]),
        "sampler": node("KSamplerSelect", sampler_name="res_multistep"),
        "sigmas": node("BasicScheduler", model=["lora", 0], scheduler="simple", steps=steps, denoise=1.0),
        "noise": node("RandomNoise", noise_seed=seed),
        "sample": node("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0], sampler=["sampler", 0],
                       sigmas=["sigmas", 0], latent_image=["ends", 1]),
        "decode": node("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "save": node("SaveImage", images=["decode", 0], filename_prefix=name),
    }


def read_prompt(path):
    """The prompt inside the settings file, which starts with other lines."""
    text = Path(path).read_text(encoding="utf-8")
    if LORA_PROMPT_START not in text:
        raise SystemExit(f"{path} does not hold the prompt of the LoRA")
    return " ".join(text[text.index(LORA_PROMPT_START):].split())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture")
    parser.add_argument("prompt")
    parser.add_argument("out_dir")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--comfyui", required=True, help="folder of ComfyUI")
    parser.add_argument("--server", default=SERVER)
    args = parser.parse_args()

    out, name = Path(args.out_dir), f"orbit_{int(time.time())}_{args.seed}"
    picture = give_picture(args.comfyui, args.picture, f"{name}.png")
    pictures, seconds = run(args.comfyui, workflow(picture, read_prompt(args.prompt), args.seed, name=name), args.server)
    out.mkdir(parents=True, exist_ok=True)
    for i, picture in enumerate(pictures):
        shutil.copy(picture, out / f"{i:03d}.png")
    print(f"{len(pictures)} frames in {out}, {seconds:.0f} s")


if __name__ == "__main__":
    main()
