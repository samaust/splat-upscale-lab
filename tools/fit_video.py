"""Fit a splat of a person to a video in which they turn around once, in front of a fixed camera.

    python tools/fit_video.py START.ply FRAMES camera.json OUTPUT.ply

START is a rough splat of the person in the pose of the first frame, Z up, e.g. from methods/orbit_splat. It gives
the first idea of the shape, and what the video does not show, like the top of the head. FRAMES comes from
video_frames.py. camera.json holds the camera of the first frame relative to START: rotation, shift (world to
camera, OpenCV), focal and size in pixels. locate_photos.py finds it.

  1. How far the person has turned in each frame, from comparing it with START at every angle.
  2. The exact position of the body, and of the head relative to it, in each frame.
  3. The splat and all positions together, until the splat looks like every frame. Step 2 is repeated a few times
     on the way, because a better splat gives better positions, and the other way around.

Frames marked as kept are not used. The motion is saved beside the output, for score_video.py.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from fit_splat import Trainer, image_loss, shuffled
from refine_splat import load_pair, perceptual_loss, reduce
from splats import DEVICE, load_ply, save_ply
from turning import Frames, Person, View, align, rough_turns, save_motion


def cut_boxes(frames, person_box, camera, head_middle, face_height):
    """The box around the whole person, and a square around the head wherever it goes."""
    left, top, right, bottom = person_box
    R, shift = np.array(camera["rotation"]), np.array(camera["shift"])
    seen = R @ np.asarray(head_middle) + shift
    x, y = seen[:2] / seen[2] * camera["focal"] + np.array(camera["size"]) / 2
    half = 1.25 * face_height / seen[2] * camera["focal"]
    head = [max(x - 1.15 * half, 0), max(y - half, 0), min(x + 1.15 * half, camera["size"][0]), min(y + half, camera["size"][1])]
    return [left, top, right, bottom], [round(v) for v in head]


def with_harmonics(splat, degree):
    """The splat with room for view-dependent colour up to this degree."""
    count, wanted = splat["shN"].shape[1], (degree + 1) ** 2 - 1
    rest = splat["shN"][:, :wanted]
    if count < wanted:
        rest = torch.cat([rest, torch.zeros(len(rest), wanted - count, 3, device=rest.device)], 1)
    return {**splat, "shN": rest}


def place_frames(splat, person, turns, poses, views, pictures, blurs=(0.025, 0)):
    """Better poses for the splat as it is now, and the mean mismatch. The first frame stays: it defines the pose."""
    poses, errors = poses.clone(), []
    for i in range(1, len(turns)):
        targets = [(view, frames[i].float() / 255) for view, frames in zip(views, pictures)]
        poses[i], error = align(splat, person, turns[i], poses[i], targets, blurs=blurs)
        errors.append(error)
    return poses, float(np.mean(errors))


def find_motion(splat, person, views, pictures, log=print):
    """Turns and poses of all frames."""
    small, middle, head = views
    turns, offsets = rough_turns(splat, person, small, pictures[0].float() / 255)
    log(f"The person turns {turns[-1]:+.0f} degrees in total, {turns.min():.0f} to {turns.max():.0f}")
    depth = (small.viewmat[:3, :3] @ person.axis + small.viewmat[:3, 3])[2]
    # Pixels to metres, along the camera's right and down directions.
    shifts = torch.tensor(offsets, dtype=torch.float32, device=DEVICE) * depth / small.K[0, 0] @ small.viewmat[:2, :3]
    poses = torch.zeros(len(turns), 12, device=DEVICE)
    poses[:, 3:6] = shifts
    poses[0] = 0
    # The body first, then the head as well.
    for i in range(1, len(turns)):
        poses[i], _ = align(splat, person, turns[i], poses[i], [(middle, pictures[1][i].float() / 255)], head=False)
    poses, error = place_frames(splat, person, turns, poses, (middle, head), pictures[1:])
    log(f"All frames placed, mismatch {error:.3f}")
    ahead = torch.rad2deg(poses[:, 8])
    log(f"The head is {ahead.min().item():+.0f} to {ahead.max().item():+.0f} degrees ahead of the body")
    return turns, poses


def train(splat, person, turns, poses, views, pictures, steps, place=None, place_at=(0.1, 0.25, 0.45), film=None,
          film_share=0.15, head_share=0.6, perceptual=None, perceptual_weight=0.1, crop=256, pose_rate=3e-4, max_gaussians=600_000, log_every=1000, seed=0):
    """`place(splat, poses)` gives new poses, at these parts of the way."""
    torch.manual_seed(seed)
    body, head = views
    pauses = {round(part * steps) for part in place_at} if place else set()
    trainer = Trainer(splat, steps, scale=3.0)  # the camera is about 3 m away, like in an ordinary capture
    # A parameter for each frame: Adam leaves those alone that were not drawn. The first frame defines the pose.
    motion = [p.clone().requires_grad_() for p in poses]
    optimizer = torch.optim.Adam([{"params": [p]} for p in motion[1:]], lr=pose_rate)
    decay = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.05 ** (1 / steps))
    order = {id(v): shuffled(len(turns), 10 * steps) for v in views}
    degree = int(round((splat["shN"].shape[1] + 1) ** 0.5)) - 1
    white = torch.ones(3, device=DEVICE)
    for step in range(steps):
        if step in pauses:
            now = {k: v.detach() for k, v in trainer.splat.items()}
            poses, error = place(now, torch.stack([p.detach() for p in motion]))
            print(f"step {step}: frames placed again, mismatch {error:.3f}", flush=True)
            for parameter, better in zip(motion, poses):
                parameter.data.copy_(better)
                optimizer.state.pop(parameter, None)
        if film is not None and torch.rand(()).item() < film_share:
            # What the video does not show must stay as it was.
            i = torch.randint(len(film["viewmats"]), ()).item()
            size = film["high_size"]
            picture, alpha = trainer.draw(film["viewmats"][i], film["high_K"], size, white)
            both = torch.cat([picture - (1 - alpha) * white, alpha], -1)
            before = torch.cat([film["color"][i], film["alpha"][i]], -1)
            loss = 0.5 * (reduce(both, size // film["size"]) - before).abs().mean()
        else:
            view, frames = (head, pictures[1]) if torch.rand(()).item() < head_share else (body, pictures[0])
            i = next(order[id(view)])
            background = torch.rand(3, device=DEVICE)
            target = frames[i].float() / 255
            target = target[..., :3] + (1 - target[..., 3:]) * background
            current = dict(trainer.splat)
            if step < steps // 6:  # first the plain colours, then the shading
                current["shN"] = current["shN"][:, :0]
            picture, _, trainer.info = view.draw(current, person, turns[i], motion[i], background)
            loss = image_loss(picture, target)
            if perceptual:
                y = torch.randint(0, max(view.height - crop, 0) + 1, ()).item()
                x = torch.randint(0, max(view.width - crop, 0) + 1, ()).item()
                loss = loss + perceptual_weight * perceptual(picture[y:y + crop, x:x + crop], target[y:y + crop, x:x + crop])
            if degree:
                loss = loss + 1e-3 * (trainer.splat["shN"] ** 2).mean()
            loss = loss + 1e-3 * (motion[i][6:] ** 2).sum()
        if len(trainer.splat["means"]) > max_gaussians:
            trainer.strategy.refine_stop_iter = 0
        trainer.update(loss, log_every)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        decay.step()
    return {k: v.detach() for k, v in trainer.splat.items()}, torch.stack([p.detach() for p in motion])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start")
    parser.add_argument("frames")
    parser.add_argument("camera")
    parser.add_argument("output")
    parser.add_argument("--steps", type=int, default=12_000)
    parser.add_argument("--harmonics", type=int, default=2, help="degree of the view-dependent colours, 0 for none")
    parser.add_argument("--height", type=int, default=1080, help="of the picture of the whole person, in pixels")
    parser.add_argument("--head-height", type=int, default=800)
    parser.add_argument("--max-gaussians", type=int, default=600_000)
    parser.add_argument("--perceptual-weight", type=float, default=0.1)
    parser.add_argument("--film", help="pictures of the start splat from orbit_frames.py (default: made here)")
    args = parser.parse_args(argv)

    from locate_photos import FaceFinder, find_head

    splat = load_ply(args.start)
    camera = json.loads(Path(args.camera).read_text())
    frames = Frames(args.frames, kept=False)
    if frames.size != list(camera["size"]):
        raise SystemExit(f"The frames have {frames.size} pixels, the camera {camera['size']}")
    marks, middle, face = find_head(splat, FaceFinder())
    solid = splat["means"][torch.sigmoid(splat["opacities"]) > 0.05]
    trunk = solid[(solid[:, 2] < marks[152][2] - face) & (solid[:, 2] > marks[152][2] - 3 * face)]
    axis = [*trunk[:, :2].median(0).values.tolist(), float(middle[2] - 2 * face)]
    # The neck bends below the chin, near the middle of the neck from front to back.
    person = Person(axis, [axis[0], axis[1], float(marks[152][2] - 0.25 * face)], 0.1 * face)
    boxes = cut_boxes(frames, frames.box(), camera, middle, face)
    height = boxes[0][3] - boxes[0][1]
    views = [View(camera, boxes[0], min(h, height)) for h in (96, 270, args.height)]
    views += [View(camera, boxes[1], min(h, boxes[1][3] - boxes[1][1])) for h in (200, args.head_height)]
    small, middle_view, body, head_small, head = views
    print(f"{len(frames)} frames, whole person {body.width} x {body.height}, head {head.width} x {head.height}")
    cuts = frames.cut(views)
    turns, poses = find_motion(splat, person, (small, middle_view, head_small), (cuts[0], cuts[1], cuts[3]))

    out = Path(args.output)
    film = args.film
    if not film:
        from orbit_frames import film as record
        from orbit_frames import framing, orbit

        center, size = framing(splat)
        film = out.with_name(out.stem + "_film")
        record(splat, film, orbit(center, size / math.sin(math.radians(15)) * 1.02, 90, 3, -15, 60), math.radians(30), 256)
    perceptual = perceptual_loss() if args.perceptual_weight else None

    def place(now, poses):
        return place_frames(now, person, turns, poses, (middle_view, head_small), (cuts[1], cuts[3]))

    result, poses = train(with_harmonics(splat, args.harmonics), person, turns, poses, (body, head), (cuts[2], cuts[4]), args.steps,
                          place, film=load_pair(film, size=1024),
                          perceptual=perceptual, perceptual_weight=args.perceptual_weight,
                          max_gaussians=args.max_gaussians)
    save_ply(out, result)
    save_motion(out.with_suffix(".json"), camera, person, boxes, frames, turns, poses)
    print(f"Saved {out} and its motion")


if __name__ == "__main__":
    main()
