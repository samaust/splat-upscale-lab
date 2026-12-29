"""Fit a splat of a person to a video in which they turn around in front of a camera.

    python tools/fit_video.py START.ply FRAMES camera.json OUTPUT.ply

START is a rough splat of the person in the pose of the first frame, Z up, e.g. from methods/orbit_splat. It gives
the first idea of the shape, and what the video does not show, like the top of the head. FRAMES comes from
video_frames.py. camera.json holds the camera of the first frame relative to START: rotation, shift (world to
camera, OpenCV), focal and size in pixels. locate_photos.py finds it.

With --moving-camera, the camera may rise, come nearer and shake during the video, for example when someone films
from the height of the face to above the head. It must keep its zoom. This shows the person from more sides.

  1. How far the person has turned in each frame, from comparing it with START at every angle. If the camera moves,
     also how much higher and nearer it is.
  2. The exact position of the body, and of the head relative to it, in each frame.
  3. The splat and all positions together, until the splat looks like every frame. Step 2 is repeated a few times
     on the way, because a better splat gives better positions, and the other way around.

A START that is sharp all around, e.g. from experiments/real_person_orbits.sh, needs --sharp-start. Then what is seen
from more than 25 degrees above, where the video does not decide, is held to sharp pictures of START, also of the head.
--sharp-below -60 does the same for the view from 25 to 60 degrees below, if START is good there.

--finer 4 draws the splat with 4 x 4 times as many pixels as the frames, and averages them to compare. Many frames
together hold more detail than each one alone, and this brings it out without AI, on the whole person.

--sharp-heads takes enlarged pictures of the head from sharp_heads.py, for a face with few pixels.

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
from turning import Frames, Person, View, align, head_views, rough_ways, save_motion


def with_harmonics(splat, degree):
    """The splat with room for view-dependent colour up to this degree."""
    count, wanted = splat["shN"].shape[1], (degree + 1) ** 2 - 1
    rest = splat["shN"][:, :wanted]
    if count < wanted:
        rest = torch.cat([rest, torch.zeros(len(rest), wanted - count, 3, device=rest.device)], 1)
    return {**splat, "shN": rest}


def place_frames(splat, person, ways, poses, views, pictures, blurs=(0.025, 0), head=True):
    """Better ways and poses for the splat as it is now, and the mean mismatch. The first frame stays: it defines the pose."""
    ways, poses, errors = ways.clone(), poses.clone(), []
    for i in range(1, len(ways)):
        targets = [(view[i], frames[i].float() / 255) for view, frames in zip(views, pictures)]
        poses[i], error = align(splat, person, ways[i], poses[i], targets, blurs=blurs, head=head)
        if person.moving_camera:
            ways[i], poses[i] = person.settle(ways[i], poses[i])
        errors.append(error)
    return ways, poses, float(np.mean(errors))


def find_ways(splat, person, small, middle, pictures, log=print):
    """The way of each frame, from the whole person."""
    if person.moving_camera:
        ways = rough_ways(splat, person, small[0], pictures[0].float() / 255, 48, range(-30, 71, 10), [1.15**k for k in range(-3, 5)])
    else:
        ways = rough_ways(splat, person, small[0], pictures[0].float() / 255)
    poses = torch.zeros(len(ways), 12, device=DEVICE)
    if not person.moving_camera:  # what is left of the movement is small, and is held to that
        poses[:, 3:6], ways[:, 2:] = ways[:, 2:].clone(), 0
    turns = ways[:, 0]
    log(f"The person turns {turns[-1].item():+.0f} degrees in total, {turns.min().item():.0f} to {turns.max().item():.0f}")
    for blurs in ((0.06, 0.025, 0), (0.025, 0))[:1 + person.moving_camera]:
        ways, poses, error = place_frames(splat, person, ways, poses, (middle,), pictures[1:], blurs, head=False)
    if person.moving_camera:
        log(f"The camera is {ways[:, 1].min().item():.0f} to {ways[:, 1].max().item():.0f} degrees higher than in the first frame")
    log(f"Bodies placed, mismatch {error:.3f}")
    return ways, poses


def train(splat, person, ways, poses, views, pictures, steps, place=None, place_at=(0.1, 0.25, 0.45), films=(),
          film_share=0.15, head_share=0.6, perceptual=None, perceptual_weight=0.1, crop=256, pose_rate=3e-4, max_gaussians=600_000, log_every=1000, seed=0):
    """`views` holds, for the whole person and for the head, a list with a View for each frame.

    `place(splat, ways, poses)` gives better ones and the mismatch, at these parts of the training.
    """
    torch.manual_seed(seed)
    body, head = views
    pauses = {round(part * steps) for part in place_at} if place else set()
    trainer = Trainer(splat, steps, scale=3.0)  # the camera is about 3 m away, like in an ordinary capture
    # A parameter for each frame: Adam leaves those alone that were not drawn. The first frame defines the pose.
    motion = [p.clone().requires_grad_() for p in poses]
    optimizer = torch.optim.Adam([{"params": [p]} for p in motion[1:]], lr=pose_rate)
    decay = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.05 ** (1 / steps))
    order = {id(v): shuffled(len(ways), 10 * steps) for v in views}
    degree = int(round((splat["shN"].shape[1] + 1) ** 0.5)) - 1
    white = torch.ones(3, device=DEVICE)
    for step in range(steps):
        if step in pauses:
            now = {k: v.detach() for k, v in trainer.splat.items()}
            ways, poses, error = place(now, ways, torch.stack([p.detach() for p in motion]))
            print(f"step {step}: frames placed again, mismatch {error:.3f}", flush=True)
            for parameter, better in zip(motion, poses):
                parameter.data.copy_(better)
                optimizer.state.pop(parameter, None)
        if films and torch.rand(()).item() < film_share:
            # What the video does not show must stay as it was.
            film = films[torch.randint(len(films), ()).item()]
            i = torch.randint(len(film["viewmats"]), ()).item()
            size = film["high_size"]
            picture, alpha = trainer.draw(film["viewmats"][i], film["high_K"], size, white)
            both = torch.cat([picture - (1 - alpha) * white, alpha], -1)
            before = torch.cat([film["color"][i], film["alpha"][i]], -1)
            loss = 0.5 * (reduce(both, size // film["size"]) - before).abs().mean()
        else:
            view, frames = (head, pictures[1]) if torch.rand(()).item() < head_share else (body, pictures[0])
            i = next(order[id(view)])
            view = view[i]
            background = torch.rand(3, device=DEVICE)
            target = frames[i].float() / 255
            target = target[..., :3] + (1 - target[..., 3:]) * background
            current = dict(trainer.splat)
            if step < steps // 6:  # first the plain colours, then the shading
                current["shN"] = current["shN"][:, :0]
            picture, _, trainer.info = view.draw(current, person, ways[i], motion[i], background)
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
    return {k: v.detach() for k, v in trainer.splat.items()}, ways, torch.stack([p.detach() for p in motion])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start")
    parser.add_argument("frames")
    parser.add_argument("camera")
    parser.add_argument("output")
    parser.add_argument("--moving-camera", action="store_true", help="the camera moves, for example upwards")
    parser.add_argument("--steps", type=int, default=12_000)
    parser.add_argument("--harmonics", type=int, default=2, help="degree of the view-dependent colours, 0 for none")
    parser.add_argument("--height", type=int, default=1080, help="of the picture of the whole person, in pixels")
    parser.add_argument("--head-height", type=int, default=800)
    parser.add_argument("--max-gaussians", type=int, default=600_000)
    parser.add_argument("--perceptual-weight", type=float, default=0.1)
    parser.add_argument("--sharp-start", action="store_true", help="START is sharp all around: keep its view from above")
    parser.add_argument("--sharp-below", type=float, default=0, metavar="DEGREES", help="with --sharp-start: also from below, e.g. -60")
    parser.add_argument("--sharp-heads", metavar="FOLDER", help="enlarged pictures of the head, from sharp_heads.py")
    parser.add_argument("--finer", type=int, default=1, help="draw this many times finer than the frames, e.g. 4 for a small video")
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
    right = np.array(camera["rotation"][0]) * [1, 1, 0]
    # The neck bends below the chin, near the middle of the neck from front to back.
    person = Person(axis, [axis[0], axis[1], float(marks[152][2] - 0.25 * face)], 0.1 * face, right / np.linalg.norm(right),
                    args.moving_camera)
    whole, head = frames.box(), [*(float(v) for v in middle), 1.25 * float(face)]
    high = whole[3] - whole[1]
    small, middle_view, body = ([View(camera, whole, min(h, high))] * len(frames) for h in (48 if args.moving_camera else 96, 270, args.height))
    print(f"{len(frames)} frames, whole person {body[0].width} x {body[0].height}")
    cuts = frames.cut((small, middle_view))
    ways, poses = find_ways(splat, person, small, middle_view, cuts)
    # The head has its own pictures, which follow it.
    sharp = None
    if args.sharp_heads:
        from sharp_heads import SharpHeads

        sharp = SharpHeads(args.sharp_heads)
    near = [head_views(camera, person, head, ways, poses, frames.size, h, finer)
            for h, finer in ((200, 1), (args.head_height, sharp.factor if sharp else 1))]
    cuts += frames.cut((*near, body))
    if sharp:  # the positions are still found with the video itself
        parts = [sharp.cut(near[1][i], frames.rows[i]["frame"], frames.read(i)) for i in range(len(frames))]
        cuts[3] = torch.from_numpy((np.stack(parts) * 255).round().clip(0, 255).astype(np.uint8)).to(DEVICE)
    if args.finer > 1:  # also to find the positions, as thin Gaussians flicker when they are drawn small
        middle_view, body, *near = [[v.drawn_finer(args.finer) for v in views] for views in (middle_view, body, *near)]
        print(f"The body is drawn {body[0].finer} times finer than the frames, the head {near[1][0].finer} times")
    coarse, coarse_cuts = (middle_view, near[0]), (cuts[1], cuts[2])
    ways, poses, error = place_frames(splat, person, ways, poses, coarse, coarse_cuts)
    ahead = torch.rad2deg(poses[:, 8])
    print(f"Heads placed, {near[1][0].width} x {near[1][0].height}, mismatch {error:.3f}. "
          f"They are {ahead.min().item():+.0f} to {ahead.max().item():+.0f} degrees ahead of the body")

    out = Path(args.output)
    film = args.film
    if not film:
        from orbit_frames import film as record
        from orbit_frames import framing, orbit

        center, size = framing(splat)
        film = out.with_name(out.stem + "_film")
        record(splat, film, orbit(center, size / math.sin(math.radians(15)) * 1.02, 90, 3, -15, 60), math.radians(30), 256)
    films = [load_pair(film, size=1024)]
    if args.sharp_start:
        from orbit_frames import film as record
        from orbit_frames import framing, orbit

        close = (middle.cpu().numpy() if hasattr(middle, "cpu") else np.asarray(middle), 1.1 * float(face))
        sides = [("above", framing(splat), 25, 85), ("above_head", close, 25, 85)]
        if args.sharp_below < -25:
            sides += [("below", framing(splat), args.sharp_below, -25), ("below_head", close, args.sharp_below, -25)]
        for name, (center, size), low, high in sides:
            folder = out.with_name(f"{out.stem}_{name}")
            record(splat, folder, orbit(center, size / math.sin(math.radians(15)) * 1.02, 60, 3, low, high), math.radians(30), 768)
            films.append(load_pair(folder, size=768))
    perceptual = perceptual_loss() if args.perceptual_weight else None

    def place(now, ways, poses):
        return place_frames(now, person, ways, poses, coarse, coarse_cuts)

    result, ways, poses = train(with_harmonics(splat, args.harmonics), person, ways, poses, (body, near[1]), (cuts[4], cuts[3]),
                                args.steps, place, films=films, film_share=0.35 if args.sharp_start else 0.15, perceptual=perceptual,
                                perceptual_weight=args.perceptual_weight, max_gaussians=args.max_gaussians)
    save_ply(out, result)
    save_motion(out.with_suffix(".json"), camera, person, whole, head, frames, ways, poses)
    print(f"Saved {out} and its motion")


if __name__ == "__main__":
    main()
