"""Make one frozen orbit around a person and four clips that go over and under them, with MiniMax H3 in ComfyUI.

    python methods/multi_orbit/make_clips.py OUT_DIR --pictures front.png [right.png back.png left.png] \
        --subject "man in a grey argyle sweater and blue jeans" --prompt orbit_3ref_caption.txt --comfyui FOLDER

The pictures show the same person at rest, from the same distance, 3 wide by 4 high (of a
square one, the middle is used): only the front, front and back,
or front, their right side, back and their left side. A transparent background becomes plain grey. Real pictures of
the back and the sides make a large difference, because otherwise the model invents them.

  1. The orbit, from all pictures, with ORB360.
  2. Four clips that start from it at 0, 90, 180 and 270 degrees, with ORB360 Vertical-LoRA. Each gets the frames of
     the orbit at its start, 90 degrees further and behind. With --starts pictures, it gets the real ones instead.
     Now and then a clip starts from the wrong one of its three pictures. Then it is made again with another seed.

OUT_DIR gets frames/CLIP_NUMBER.png without compression, and frames.json with every second frame and the planned
place of its camera, for cut_out.py and find_cameras.py. Clips that are already there are kept.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "methods" / "orbit_splat"), str(Path(__file__).parent)]
from clip_paths import CLIPS, FRAMES, frame_at, planned  # noqa: E402
from comfy import SERVER, give_picture, node, run  # noqa: E402
from prompts import orbit_prompt, rise_prompt  # noqa: E402

TURNS = {1: (0,), 2: (0, 180), 4: (0, 90, 180, 270)}
LORAS = {"orbit": "minimax_h3_orb360_step1500.safetensors", "rise": "orb360_vertical_v0.1_s3000.safetensors"}
GREY = (128, 128, 128)


def workflow(pictures, prompt, lora, seed, name, size=(768, 1024), frames=FRAMES, steps=20):
    """The nodes. The pictures are what the prompt calls <Picture 1>, <Picture 2> and so on."""
    nodes = {f"picture_{i}": node("LoadImage", image=picture) for i, picture in enumerate(pictures)}
    return {
        **nodes,
        "model": node("UNETLoader", unet_name="minimax_h3_ref2va_pruned_int8_convrot.safetensors", weight_dtype="default"),
        "lora": node("LoraLoaderModelOnly", model=["model", 0], lora_name=lora, strength_model=1.0),
        "text": node("CLIPLoader", clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", type="minimax", device="default"),
        "vae": node("VAELoader", vae_name="minimax_h3_video_vae_int8_convrot.safetensors"),
        "start": node("MiniMaxH3ReferenceToVideo", clip=["text", 0], vae=["vae", 0], prompt=prompt, width=size[0],
                      height=size[1], length=frames, ref_image_size="match",
                      **{f"ref_images.ref_image_{i}": [f"picture_{i}", 0] for i in range(len(pictures))}),
        "guider": node("BasicGuider", model=["lora", 0], conditioning=["start", 0]),
        "sampler": node("KSamplerSelect", sampler_name="res_multistep"),
        "sigmas": node("BasicScheduler", model=["lora", 0], scheduler="simple", steps=steps, denoise=1.0),
        "noise": node("RandomNoise", noise_seed=seed),
        "sample": node("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0], sampler=["sampler", 0],
                       sigmas=["sigmas", 0], latent_image=["start", 1]),
        "decode": node("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "save": node("SaveImage", images=["decode", 0], filename_prefix=name),
    }


def on_grey(path, out, size=(768, 1024)):
    """A picture without transparency, in the size of the video."""
    from PIL import Image

    picture = Image.open(path).convert("RGBA")
    if picture.width == picture.height:
        side = round(picture.width * (1 - size[0] / size[1]) / 2)
        picture = picture.crop((side, 0, picture.width - side, picture.height))
    if abs(picture.width / picture.height - size[0] / size[1]) > 0.005:
        raise SystemExit(f"{path} is {picture.width} x {picture.height}, but must be 3 wide by 4 high, or square")
    # Premultiplied, so that hidden colours do not leak into the edges when it is made smaller.
    small = picture.convert("RGBa").resize(size, Image.LANCZOS).convert("RGBA")
    grey = Image.new("RGBA", size, (*GREY, 255))
    grey.alpha_composite(small)
    grey.convert("RGB").save(out)
    return out


def references(clip, count, starts):
    """What a clip gets to see: angles of the given pictures, or frames of the orbit."""
    if clip == "orbit":
        return [("picture", turn) for turn in TURNS[count]]
    start = int(clip.split("_")[1])
    kind = "picture" if starts == "pictures" else "orbit"
    return [(kind, (start + turn) % 360) for turn in (0, 270, 180)]  # the LoRA counts the side counterclockwise


def starts_from(frame, pictures, size=(96, 128)):
    """The number of the picture that a frame looks most like."""
    import numpy as np
    from PIL import Image

    def small(path):
        return np.asarray(Image.open(path).convert("RGB").resize(size, Image.BOX), dtype=float)

    seen = small(frame)
    return int(np.argmin([np.abs(small(path) - seen).mean() for path in pictures]))


def list_frames(out, every, lowest):
    """Write frames.json, with the planned place of the camera for each frame that will be used."""
    rows = []
    for clip in CLIPS:
        for frame in range(0, FRAMES, every):
            turn, height = planned(clip, frame)
            if height >= lowest:
                rows.append({"file": f"frames/{clip}_{frame:03d}.png", "clip": clip, "frame": frame, "turn": turn, "height": height})
    (out / "frames.json").write_text(json.dumps({"frames": rows}, indent=1))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir")
    parser.add_argument("--pictures", nargs="+", required=True)
    parser.add_argument("--subject", required=True, help="what the person looks like, without 'a' in front")
    parser.add_argument("--background", default="on a plain gray studio background")
    parser.add_argument("--prompt", required=True, help="orbit_3ref_caption.txt from the page of ORB360")
    parser.add_argument("--starts", choices=["orbit", "pictures"], default="orbit", help="what the vertical clips start from")
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--tries", type=int, default=3, help="seeds to try for each clip")
    parser.add_argument("--every", type=int, default=2, help="use every so many frames")
    parser.add_argument("--lowest", type=float, default=-60, help="leave out frames from further below, in degrees")
    parser.add_argument("--comfyui", required=True, help="folder of ComfyUI")
    parser.add_argument("--server", default=SERVER)
    args = parser.parse_args(argv)
    count = len(args.pictures)
    if count not in TURNS or (args.starts == "pictures" and count != 4):
        parser.error("give 1, 2 or 4 pictures, and 4 with --starts pictures")

    out = Path(args.out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "pictures").mkdir(exist_ok=True)
    given = {turn: on_grey(path, out / "pictures" / f"{turn:03d}.png") for turn, path in zip(TURNS[count], args.pictures)}
    template = Path(args.prompt).read_text(encoding="utf-8")
    for clip in CLIPS:
        if (out / "frames" / f"{clip}_{FRAMES - 1:03d}.png").exists():
            continue
        paths = [given[turn] if kind == "picture" else out / "frames" / f"orbit_{frame_at(turn):03d}.png"
                 for kind, turn in references(clip, count, args.starts)]
        prompt = orbit_prompt(template, TURNS[count]) if clip == "orbit" else rise_prompt(args.subject, args.background)
        (out / f"{clip}.txt").write_text(prompt)
        name = f"{out.name}_{clip}"
        pictures = [give_picture(args.comfyui, path, f"{name}_{i}.png") for i, path in enumerate(paths)]
        for seed in range(args.seed, args.seed + args.tries):
            nodes = workflow(pictures, prompt, LORAS[clip.split("_")[0]], seed, name)
            made, seconds = run(args.comfyui, nodes, args.server)
            if len(made) != FRAMES:
                raise SystemExit(f"{clip} has {len(made)} frames instead of {FRAMES}")
            if starts_from(made[0], paths) == 0 and starts_from(made[-1], paths) == 0:
                break
            print(f"{clip}, seed {seed}: starts or ends at the wrong picture, {seconds:.0f} s", flush=True)
        else:
            raise SystemExit(f"{clip} never started from the right picture. Try another --seed")
        for i, picture in enumerate(made):
            shutil.copy(picture, out / "frames" / f"{clip}_{i:03d}.png")
        print(f"{clip}, seed {seed}: {seconds:.0f} s", flush=True)
    print(f"{len(list_frames(out, args.every, args.lowest))} frames to use")


if __name__ == "__main__":
    main()
