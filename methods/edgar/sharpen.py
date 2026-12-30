"""Repair blurry views of a splat's head with EDGAR and one sharp photo of the same person.

    work/edgar/venv/bin/python methods/edgar/sharpen.py VIEWS PHOTO OUT_DIR

VIEWS is a folder made by tools/side_views.py. Writes OUT_DIR/<view>_<try>.png, 512 pixels wide, for
tools/pick_views.py. EDGAR works in a single step on the view itself, so it holds the pose, takes under a second
per view and hardly differs between tries. That is why many views can be used at once.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

WEIGHTS = Path(__file__).resolve().parents[2] / "work/edgar/weights"


def on_white(path):
    picture = Image.open(path).convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("views")
    parser.add_argument("photo")
    parser.add_argument("out_dir")
    parser.add_argument("--seeds", type=int, default=1, help="tries per view")
    parser.add_argument("--first-seed", type=int, default=0, help="for other tries than last time")
    parser.add_argument("--preprocessing", choices=("application", "training"), default="application",
                        help="how the photo's colours are scaled. EDGAR's authors trained with one way and made their "
                             "avatars with the other, which is the default here too")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args(argv)
    import torch
    from edgar.data import inference_tensor
    from edgar.model import EDGAR

    paths = sorted((Path(args.views) / "frames").glob("*.png"))
    if not paths:
        parser.error(f"No pictures in {args.views}/frames")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = EDGAR(sapiens_path=args.weights / "sapiens_0.3b_epoch_1600_torchscript.pt2",
                  checkpoint=args.weights / "edgar_exp6.pt", base_model=str(args.weights / "sd-turbo"))
    model.set_eval()
    device = next(model.parameters()).device

    def tensor(path, **options):
        return inference_tensor(on_white(path), preprocessing=args.preprocessing, **options)[None].to(device)

    with torch.inference_mode():
        person = model.encode_reference(tensor(args.photo, reference=True))
        for seed in range(args.seeds):
            generator = torch.Generator(device=device).manual_seed(args.first_seed + seed)
            for path in paths:
                picture = model(tensor(path), reference_features=person, generator=generator)[0]
                picture = (picture.float().cpu().permute(1, 2, 0) * 0.5 + 0.5).clamp(0, 1) * 255
                Image.fromarray(picture.round().numpy().astype(np.uint8)).save(out_dir / f"{path.stem}_{seed}.png")
    print(f"{len(paths) * args.seeds} pictures in {out_dir}")


if __name__ == "__main__":
    main()
