"""Score how much the person still looks like themselves, with a face recognition model.

    python tools/likeness.py DATA [--other OTHER_DATA] NAME=PLY ...

Each splat is drawn from the face cameras of the test set and compared with the true render:
1 is identical, and a different person usually scores well under 0.5. --other adds a different
character's true renders as a yardstick. The model is FaceNet (facenet-pytorch, MIT license),
trained on photos of real people, so use the score to compare splats, not as proof of identity.
"""
import argparse
import json
from pathlib import Path

import torch
from splats import DEVICE, load_ply, load_views, render

# The 15 face views are five angles from -60 to 60 degrees, at three heights.
ANGLES = {"front": (2,), "30 degrees": (1, 3), "60 degrees": (0, 4)}
VIEWS = {name: [i for i in range(15) if i % 5 in columns] for name, columns in ANGLES.items()}


def embed(model, pictures):
    """Face crops as FaceNet expects them: 160 px, centred values. Rocketbox faces are centred."""
    size = pictures.shape[1]
    top, left, side = int(size * 0.17), int(size * 0.2), int(size * 0.6)
    faces = pictures[:, top:top + side, left:left + side].permute(0, 3, 1, 2)
    faces = torch.nn.functional.interpolate(faces, size=(160, 160), mode="area")
    return model((faces.clamp(0, 1) * 255 - 127.5) / 128)


def true_pictures(data):
    views = load_views(data, "face")
    return views, views["color"] + 1 - views["alpha"]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("splats", nargs="+", metavar="NAME=PLY")
    parser.add_argument("--other", help="test set of a different character")
    parser.add_argument("--json", type=Path, help="also write the overall scores to this file")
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
        pictures = [render(splat, views["viewmats"][i], views["K"], views["size"], white)[0] for i in range(15)]
        rows.append((name, embed(model, torch.stack(pictures))))
    print("| Splat | Likeness | " + " | ".join(VIEWS) + " |\n| --- |" + " ---: |" * (len(VIEWS) + 1))
    overalls = {}
    for name, embedding in rows:
        score = torch.nn.functional.cosine_similarity(reference, embedding)
        # The overall score leaves out 60 degrees, where face recognition is less reliable.
        overall = score[VIEWS["front"] + VIEWS["30 degrees"]].mean()
        overalls[name] = overall.item()
        cells = [f"{score[views].mean().item():.3f}" for views in VIEWS.values()]
        print(f"| {name} | {overall.item():.3f} | " + " | ".join(cells) + " |")
    if args.json:
        args.json.write_text(json.dumps(overalls, indent=1))


if __name__ == "__main__":
    main()
