"""Compare splats of a real person with photos that were not used to make them.

    python tools/score_photos.py PLACED OUT.jpg [--same REAL_PLACED] NAME=PLY ...

PLACED comes from locate_photos.py. Each splat is drawn from the camera of each photo. Likeness is the
agreement of a face recognition model (FaceNet), 1 for identical pictures; PSNR and LPIPS cover the face.
--same gives a second set of placed photos of the same person, for the likeness between two real photos: nothing
can be expected to score higher. The cameras are estimates, so a misplaced one costs every splat some points.
"""
import argparse

import numpy as np
import torch
from compare_splats import label, lpips_metric, to_image
from PIL import Image
from splats import DEVICE, load_ply, load_views, render


def face(picture):
    """The part with the face. locate_photos.py puts it in the middle, at 45 % of the height."""
    size = picture.shape[0]
    return picture[int(size * 0.2):int(size * 0.8), int(size * 0.2):int(size * 0.8)]


def embed(model, picture):
    crop = torch.nn.functional.interpolate(face(picture).permute(2, 0, 1)[None], size=(160, 160), mode="area")
    return model((crop.clamp(0, 1) * 255 - 127.5) / 128)


def score(picture, truth, perceptual):
    a, b = face(picture).clamp(0, 1), face(truth)
    return -10 * torch.log10(((a - b) ** 2).mean()).item(), perceptual(a, b)


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("placed")
    parser.add_argument("picture")
    parser.add_argument("splats", nargs="+", metavar="NAME=PLY")
    parser.add_argument("--same", metavar="REAL_PLACED")
    args = parser.parse_args(argv)
    from facenet_pytorch import InceptionResnetV1

    model, perceptual = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE), lpips_metric()
    same = torch.nn.functional.cosine_similarity
    white = torch.ones(3, device=DEVICE)
    views = load_views(args.placed, "photos")
    truth = views["color"] + 1 - views["alpha"]
    known = [embed(model, t) for t in truth]
    columns = [[label(to_image(face(t)).resize((400, 400)), "photo") for t in truth]]
    print("| Splat | Likeness | each photo | PSNR of the face | LPIPS of the face |\n| --- | ---: | --- | ---: | ---: |")
    if args.same:
        other = load_views(args.same, "photos")
        pictures = [embed(model, t) for t in other["color"] + 1 - other["alpha"]]
        # For each photo, the real one that is most alike: usually the one from the nearest side.
        likeness = [max(same(k, p).item() for p in pictures) for k in known]
        print(f"| another real photo | {np.mean(likeness):.3f} | {' '.join(f'{v:.2f}' for v in likeness)} | | |")
    for item in args.splats:
        name, _, path = item.partition("=")
        splat = load_ply(path)
        drawn = [render(splat, m, K, views["size"], white)[0] for m, K in zip(views["viewmats"], views["Ks"])]
        likeness = [same(k, embed(model, d)).item() for k, d in zip(known, drawn)]
        psnr, lpips = np.mean([score(d, t, perceptual) for d, t in zip(drawn, truth)], axis=0)
        print(f"| {name} | {np.mean(likeness):.3f} | {' '.join(f'{v:.2f}' for v in likeness)} | {psnr:.1f} | {lpips:.3f} |")
        columns.append([label(to_image(face(d)).resize((400, 400)), name) for d in drawn])
    sheet = Image.new("RGB", (400 * len(columns), 440 * len(truth)), "white")
    for x, column in enumerate(columns):
        for y, tile in enumerate(column):
            sheet.paste(tile, (400 * x, 440 * y))
    sheet.save(args.picture, quality=92)


if __name__ == "__main__":
    main()
