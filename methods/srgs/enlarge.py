"""Enlarge photos 4 times, one by one, with the SwinIR model that comes with SRGS.

    work/srgs/venv/bin/python methods/srgs/enlarge.py PHOTO_SET OUT_DIR

PHOTO_SET is a folder made by tools/photo_set.py. SwinIR is careful: it sharpens edges and invents hardly anything.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SRGS = Path(__file__).resolve().parents[2] / "work/srgs/SRGS"
WINDOW = 8


def load_model(source):
    sys.path.insert(0, str(source))
    from models.network_swinir import SwinIR

    model = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=WINDOW, img_range=1.0, depths=[6] * 6, embed_dim=180,
                   num_heads=[6] * 6, mlp_ratio=2, upsampler="pixelshuffle", resi_connection="1conv")
    weights = torch.load(source / "model_zoo/swinir/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth", weights_only=True)
    model.load_state_dict(weights["params"])
    return model.eval()


@torch.no_grad()
def enlarge(model, picture, device):
    """(H, W, 3) bytes in, four times as many each way out. The edges are mirrored to fill the model's windows."""
    height, width = picture.shape[:2]
    pixels = torch.from_numpy(picture.copy()).permute(2, 0, 1)[None].float().to(device) / 255
    pixels = torch.nn.functional.pad(pixels, (0, -width % WINDOW, 0, -height % WINDOW), mode="reflect")
    large = model(pixels)[0, :, :height * 4, :width * 4].clamp(0, 1)
    return (large.permute(1, 2, 0) * 255).round().byte().cpu().numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo_set")
    parser.add_argument("out_dir")
    args = parser.parse_args(argv)
    paths = sorted((Path(args.photo_set) / "on_white").glob("*.png"))
    if not paths:
        parser.error(f"No pictures in {args.photo_set}/on_white")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(SRGS).to(device)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for path in paths:
        Image.fromarray(enlarge(model, np.asarray(Image.open(path).convert("RGB")), device)).save(Path(args.out_dir) / path.name)
    print(f"{len(paths)} pictures in {args.out_dir}")


if __name__ == "__main__":
    main()
