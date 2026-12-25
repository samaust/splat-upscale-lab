"""Score how much the person still looks like themselves, with a face recognition model.

    python tools/likeness.py DATA [--other OTHER_DATA] NAME=PLY ...

Each splat is drawn from the front face cameras of the test set and compared with the true render:
1 is identical, and a different person usually scores well under 0.5. --other adds a different
character's true renders as a yardstick. The model is FaceNet (facenet-pytorch, MIT license),
trained on photos of real people, so use the score to compare splats, not as proof of identity.
"""
import argparse

import torch
from splats import DEVICE, load_ply, load_views, render

# The 15 face views are five angles from -60 to 60 degrees, at three heights. Keep -30, 0 and 30.
FRONT = [i for i in range(15) if i % 5 in (1, 2, 3)]


def embed(model, pictures):
    """Face crops as FaceNet expects them: 160 px, centred values. Rocketbox faces are centred."""
    size = pictures.shape[1]
    top, left, side = int(size * 0.17), int(size * 0.2), int(size * 0.6)
    faces = pictures[:, top:top + side, left:left + side].permute(0, 3, 1, 2)
    faces = torch.nn.functional.interpolate(faces, size=(160, 160), mode="area")
    return model((faces.clamp(0, 1) * 255 - 127.5) / 128)


def true_pictures(data):
    views = load_views(data, "face")
    return views, torch.stack([views["color"][i] + 1 - views["alpha"][i] for i in FRONT])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("splats", nargs="+", metavar="NAME=PLY")
    parser.add_argument("--other", help="test set of a different character")
    args = parser.parse_args()
    from facenet_pytorch import InceptionResnetV1

    model = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
    views, truth = true_pictures(args.data)
    reference = embed(model, truth)
    rows = []
    if args.other:
        rows.append(("a different person", embed(model, true_pictures(args.other)[1])))
    white = torch.ones(3, device=DEVICE)
    for item in args.splats:
        name, _, path = item.partition("=")
        splat = load_ply(path)
        pictures = [render(splat, views["viewmats"][i], views["K"], views["size"], white)[0] for i in FRONT]
        rows.append((name, embed(model, torch.stack(pictures))))
    print("| Splat | Likeness |\n| --- | ---: |")
    for name, embedding in rows:
        print(f"| {name} | {torch.nn.functional.cosine_similarity(reference, embedding).mean().item():.3f} |")


if __name__ == "__main__":
    main()
