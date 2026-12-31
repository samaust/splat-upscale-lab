"""Score splats against the true renders they were never fitted to, and make side-by-side pictures.

    python tools/compare_splats.py DATA OUT_DIR low=low.ply upscaled=up.ply ceiling=full.ply

Scores cover the area around the subject only, on white: empty background would flatter every splat.
With "--middle 0.6" they cover only a circle in the middle of each picture, for example the head and not the clothes.

TEXTURE says how much of the fine detail (a few pixels wide, such as pores and cloth) is there and in the right place:
1 for all of it, 0 for a smooth surface or invented detail. Outlines do not count.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from splats import DEVICE, load_ply, load_views, render, ssim


def subject_box(alpha, margin=8):
    ys, xs = torch.where(alpha[..., 0] > 0)
    size = alpha.shape[0]
    return (max(ys.min().item() - margin, 0), min(ys.max().item() + margin + 1, size),
            max(xs.min().item() - margin, 0), min(xs.max().item() + margin + 1, size))


def middle_circle(size, fraction):
    """True inside a circle around the middle of the picture. 1.0 touches the picture's edges."""
    at = (torch.arange(size, device=DEVICE) + 0.5) / size * 2 - 1
    return (at[None] ** 2 + at[:, None] ** 2 <= fraction ** 2)[..., None]


def texture(image, truth, inside, sigma=3.0):
    """Correlation of the fine detail of two (H, W, 3) pictures where `inside` (H, W, 1) holds, away from its edges."""
    reach = int(3 * sigma)
    kernel = torch.exp(-(torch.arange(-reach, reach + 1, dtype=image.dtype, device=image.device) ** 2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    def blur(t):
        t = torch.nn.functional.conv2d(t, kernel[None, None, :, None], padding=(reach, 0))
        return torch.nn.functional.conv2d(t, kernel[None, None, None, :], padding=(0, reach))

    where = blur(inside[None, ..., 0][None].to(image.dtype))[0, 0] > 0.999
    a, b = ((t - blur(t))[0, 0][where] for t in (p.mean(-1)[None, None] for p in (image, truth)))
    if len(a) < 2:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    return ((a * b).mean() / ((a * a).mean() * (b * b).mean()).sqrt().clamp(min=1e-8)).item()


def lpips_metric():
    import lpips

    model = lpips.LPIPS(net="alex", verbose=False).to(DEVICE).eval()
    return lambda a, b: model(*(t.permute(2, 0, 1)[None] * 2 - 1 for t in (a, b))).item()


def label(image, text):
    strip = Image.new("RGB", (image.width, 40), "white")
    ImageDraw.Draw(strip).text((8, 6), text, fill="black", font=ImageFont.load_default(24))
    out = Image.new("RGB", (image.width, image.height + 40))
    out.paste(strip, (0, 0))
    out.paste(image, (0, 40))
    return out


def to_image(tensor):
    return Image.fromarray((tensor.clamp(0, 1) * 255).round().byte().cpu().numpy())


@torch.no_grad()
def compare(data, out_dir, splats, sets=("test", "face"), perceptual=None, picture_size=512, middle=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    white = torch.ones(3, device=DEVICE)
    results = {}
    for name in sets:
        views = load_views(data, name)
        for i, viewmat in enumerate(views["viewmats"]):
            truth = views["color"][i] + (1 - views["alpha"][i]) * white
            y0, y1, x0, x1 = subject_box(views["alpha"][i])
            # The same square around the subject for every column of the picture.
            side = min(max(y1 - y0, x1 - x0), views["size"])
            top = min(max((y0 + y1 - side) // 2, 0), views["size"] - side)
            left = min(max((x0 + x1 - side) // 2, 0), views["size"] - side)
            tiles = [("truth", truth)]
            for label_text, splat in splats.items():
                image = render(splat, viewmat, views["Ks"][i], views["size"], white)[0].clamp(0, 1)
                if "known" in views:  # no score for what the camera did not see
                    image = torch.where(views["known"][i], image, truth)
                if middle:
                    counts = middle_circle(views["size"], middle)
                    by0, by1, bx0, bx1 = subject_box(counts, margin=0)
                    a, b = (torch.where(counts, p, white)[by0:by1, bx0:bx1] for p in (image, truth))
                    if "known" in views:
                        counts = counts & views["known"][i]
                    error = ((image - truth) ** 2)[counts[..., 0]].mean()
                else:
                    a, b = image[y0:y1, x0:x1], truth[y0:y1, x0:x1]
                    error = ((a - b) ** 2).mean()
                scores = results.setdefault(label_text, {}).setdefault(name, {})
                scores.setdefault("psnr", []).append(-10 * torch.log10(error).item())
                scores.setdefault("ssim", []).append(ssim(a, b).item())
                inside = views["alpha"][i] > 0.99
                if middle:
                    inside = inside & middle_circle(views["size"], middle)
                if "known" in views:
                    inside = inside & views["known"][i]
                scores.setdefault("texture", []).append(texture(image, truth, inside))
                if perceptual:
                    scores.setdefault("lpips", []).append(perceptual(a, b))
                tiles.append((label_text, image))
            row = [label(to_image(t[top:top + side, left:left + side]).resize((picture_size,) * 2, Image.LANCZOS), n)
                   for n, t in tiles]
            Image.fromarray(np.concatenate([np.asarray(r) for r in row], axis=1)).save(
                out_dir / f"{name}_{i:03d}.jpg", quality=92)
    (out_dir / "scores.json").write_text(json.dumps(results, indent=1))
    return {s: {n: {m: sum(v) / len(v) for m, v in ms.items()} for n, ms in ns.items()} for s, ns in results.items()}


def table(means, counts):
    sets = list(next(iter(means.values())))
    metrics = list(next(iter(means.values()))[sets[0]])
    head = ["Splat", "Gaussians"] + [f"{n} {m.upper()}" for n in sets for m in metrics]
    lines = ["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)]
    for name, scores in means.items():
        cells = [f"{scores[n][m]:.{2 if m == 'psnr' else 3}f}" for n in sets for m in metrics]
        lines.append(f"| {name} | {counts[name]:,} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("out_dir")
    parser.add_argument("splats", nargs="+", metavar="NAME=PLY")
    parser.add_argument("--sets", nargs="+", default=["test", "face"], help="views to compare with (default: test face)")
    parser.add_argument("--middle", type=float, help="score only a circle in the middle, as a part of the picture's size")
    args = parser.parse_args()
    splats = {}
    for item in args.splats:
        name, _, path = item.partition("=")
        if not path:
            parser.error(f"expected NAME=PLY, got {item}")
        splats[name] = load_ply(path)
    means = compare(args.data, args.out_dir, splats, args.sets, lpips_metric(), middle=args.middle)
    report = table(means, {n: len(s["means"]) for n, s in splats.items()})
    (Path(args.out_dir) / "scores.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
