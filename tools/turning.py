"""Shared parts for a person who turns around in front of a fixed camera.

The splat stays in the pose of the first frame. Each other frame gets a movement of the whole person, and one of
the head on top, because people turn their head before their body. Both blend into each other along the neck.
The light stands still while the person turns, so the shading depends only on the direction from which each
point is seen. The view-dependent colours of the splat can hold exactly that.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from splats import DEVICE, rasterize

SH0 = 0.28209479177387814


def quaternion(turn):
    """Unit quaternions (w, x, y, z) from rotation vectors (..., 3)."""
    half = torch.sqrt((turn**2).sum(-1, keepdim=True) + 1e-16) / 2
    return torch.cat([torch.cos(half), turn * torch.sinc(half / math.pi) / 2], -1)


def times(a, b):
    """Product of quaternions: first b, then a."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def rotate(q, points):
    """Points (N, 3) turned by unit quaternions (N, 4) or (4,)."""
    axis = q[..., 1:].expand_as(points)
    across = 2 * torch.linalg.cross(axis, points)
    return points + q[..., :1] * across + torch.linalg.cross(axis, across)


class Person:
    """Where the parts of the person are in the first frame: the axis to turn around, and the neck."""

    def __init__(self, axis, neck, softness):
        self.axis, self.neck, self.softness = [torch.as_tensor(v, dtype=torch.float32, device=DEVICE) for v in
                                               (axis, neck, softness)]

    def move(self, turn, pose, means, quats):
        """Points and their rotations in one frame. `pose` holds turn and shift of the body, then of the head."""
        share = torch.sigmoid((means[:, 2:].detach() - self.neck[2]) / self.softness)
        head = quaternion(share * pose[6:9])
        body = times(quaternion(pose[:3]), quaternion(torch.tensor([0, 0, math.radians(turn)], device=DEVICE)))
        points = rotate(head, means - self.neck) + self.neck + share * pose[9:12]
        points = rotate(body, points - self.axis) + self.axis + pose[3:6]
        moved = times(body, head)
        return points, times(moved, quats), moved


class View:
    """A part of the camera's picture, reduced to the wanted size."""

    def __init__(self, camera, box, height):
        (self.x, self.y, right, bottom), focal = box, camera["focal"]
        self.box = tuple(int(v) for v in box)
        self.scale = height / (bottom - self.y)
        self.height, self.width = height, round((right - self.x) * self.scale)
        middle = [camera["size"][0] / 2, camera["size"][1] / 2]
        self.K = torch.tensor([[focal * self.scale, 0, (middle[0] - self.x) * self.scale],
                               [0, focal * self.scale, (middle[1] - self.y) * self.scale], [0, 0, 1]],
                              dtype=torch.float32, device=DEVICE)
        self.viewmat = torch.eye(4, device=DEVICE)
        self.viewmat[:3, :3] = torch.tensor(camera["rotation"], device=DEVICE)
        self.viewmat[:3, 3] = torch.tensor(camera["shift"], device=DEVICE)

    def cut(self, picture):
        """This part of a full RGBA byte picture, with colours multiplied by alpha."""
        left, top, right, bottom = self.box
        part = picture[top:bottom, left:right].astype(np.float32) / 255
        part[..., :3] *= part[..., 3:]
        way = cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LINEAR
        return cv2.resize(part, (self.width, self.height), interpolation=way)

    def draw(self, splat, person, turn, pose, background):
        """Picture and coverage of the person in one frame, and gsplat's info."""
        quats = torch.nn.functional.normalize(splat["quats"], dim=1)
        points, quats, moved = person.move(turn, pose, splat["means"], quats)
        rgb = splat["sh0"][:, 0] * SH0
        if splat["shN"].shape[1]:
            from gsplat.cuda._torch_impl import _eval_sh_bases_fast

            eye = -self.viewmat[:3, :3].T @ self.viewmat[:3, 3]
            back = moved * torch.tensor([1, -1, -1, -1], device=DEVICE)
            seen = rotate(back, torch.nn.functional.normalize(points - eye, dim=1))  # as from the first frame's pose
            bases = _eval_sh_bases_fast(splat["shN"].shape[1] + 1, seen)[:, 1:]
            rgb = rgb + torch.einsum("nk,nkc->nc", bases, splat["shN"])
        return rasterize(points, quats, splat["scales"].exp(), torch.sigmoid(splat["opacities"]), (rgb + 0.5).clamp_min(0),
                         self.viewmat, self.K, self.width, self.height, background)


class Frames:
    """The cut-out frames of a folder with frames.json, in full size, read when needed."""

    def __init__(self, folder, kept=None):
        self.folder = Path(folder)
        info = json.loads((self.folder / "frames.json").read_text())
        self.size = info["size"]
        self.rows = [r for r in info["frames"] if kept is None or r["kept"] == kept]
        self.seconds = np.array([r["seconds"] for r in self.rows])

    def __len__(self):
        return len(self.rows)

    def read(self, i):
        path = self.folder / self.rows[i]["file"]
        picture = np.asarray(Image.open(path))
        if picture.shape[2] == 3:  # the outline is in a file of its own
            mask = np.asarray(Image.open(self.folder / "masks" / f"{path.stem}.png").convert("L"))
            picture = np.dstack([picture, mask])
        return picture

    def cut(self, views):
        """For each view, the parts of all frames as bytes. Reads every frame once."""
        parts = [[] for _ in views]
        for i in range(len(self)):
            picture = self.read(i)
            for part, view in zip(parts, views):
                part.append((view.cut(picture) * 255).round().astype(np.uint8))
        return [torch.from_numpy(np.stack(part)).to(DEVICE) for part in parts]

    def box(self, margin=0.03):
        """The part of the picture that the person ever covers."""
        low, high = np.array(self.size), np.zeros(2, int)
        for i in range(len(self)):
            ys, xs = np.nonzero(self.read(i)[..., 3] > 127)
            low, high = np.minimum(low, [xs.min(), ys.min()]), np.maximum(high, [xs.max() + 1, ys.max() + 1])
        extra = round(margin * (high - low).max())
        return *np.maximum(low - extra, 0).tolist(), *np.minimum(high + extra, self.size).tolist()


def blurred(picture, width):
    """(H, W, C) with a box blur, twice, so that a small offset still shows which way to go."""
    if width < 2:
        return picture
    width = width // 2 * 2 + 1
    p = picture.permute(2, 0, 1)[None]
    for _ in range(2):
        p = torch.nn.functional.avg_pool2d(p, width, 1, width // 2, count_include_pad=False)
    return p[0].permute(1, 2, 0)


# How far each number of a pose is moved to see its effect, and how large it may be expected to get. The body
# hardly leans, stays within some centimetres of the same spot, and holds the head by the neck. In metres and radians.
NUDGE = [0.01, 0.01, 0.01, 0.004, 0.004, 0.004] * 2
USUAL = [0.1, 0.1, 1.0, 0.05, 0.05, 0.05, 0.3, 0.3, 0.5, 0.02, 0.02, 0.02]


@torch.no_grad()
def align(splat, person, turn, pose, targets, steps=12, blurs=(0.06, 0.025, 0), head=True):
    """Improve one frame's pose until the splat looks like it. `targets` are pairs of a View and its picture.

    Each step moves every number of the pose a little to see how the picture changes, and solves for the change of
    all of them that explains the difference best (Gauss-Newton with damping). `blurs` are parts of the picture's
    height: first a blurry comparison that works from far away, then sharper ones. Returns the pose and the mean
    difference on the person.
    """
    black = torch.zeros(3, device=DEVICE)
    active = list(range(12 if head else 6))
    usual = torch.tensor(USUAL, device=DEVICE)[active]

    def seen(pose, blur):
        parts = []
        for view, target in targets:
            picture, alpha, _ = view.draw(splat, person, turn, pose, black)
            width = round(blur * view.height)
            parts.append(blurred(torch.cat([picture, alpha], -1), width).ravel() / target[..., 3].sum().clamp_min(1).sqrt())
        return torch.cat(parts)

    def cost(off, pose, area):
        # Differences count linearly, not squared, so that a wrong colour somewhere does not decide everything.
        return (off.abs() * area).sum() + 0.02 * ((pose[active] / usual) ** 2).sum()

    for blur in blurs:
        wanted, area = [], []
        for view, target in targets:
            part = target[..., 3].sum().clamp_min(1).sqrt()
            wanted.append(blurred(target, round(blur * view.height)).ravel() / part)
            area.append(torch.full_like(wanted[-1], 1 / part.item()))
        wanted, area = torch.cat(wanted), torch.cat(area)
        damping = 1e-2
        off = seen(pose, blur) - wanted
        now = cost(off, pose, area)
        for _ in range(steps):
            effect = []
            for k in active:
                moved = pose.clone()
                moved[k] += NUDGE[k]
                effect.append((seen(moved, blur) - wanted - off) / NUDGE[k])
            effect = torch.stack(effect, 1)
            weight = area / (off.abs() + 0.02 * area)
            normal = effect.T @ (effect * weight[:, None]) + torch.diag(0.04 / usual**2)
            slope = effect.T @ (off * weight) + 0.04 * pose[active] / usual**2
            better = False
            for _ in range(4):
                change = torch.linalg.solve(normal + damping * torch.diag(normal.diag()), slope)
                tried = pose.clone()
                tried[active] -= change
                tried_off = seen(tried, blur) - wanted
                then = cost(tried_off, tried, area)
                if then < now:
                    better = now - then > 1e-4 * now
                    pose, off, now, damping = tried, tried_off, then, max(damping / 5, 1e-4)
                    break
                damping *= 5
            if not better:
                break
    return pose, now.item()


@torch.no_grad()
def rough_turns(splat, person, view, targets, count=72, stiffness=0.02):
    """The turn of each frame in degrees, from comparing small pictures with the splat at every angle.

    One frame alone can be ambiguous, so the best smooth path through all frames wins. It starts at 0 degrees.
    Also gives the sideways and vertical offset of each frame, in pixels of the view.
    """
    black, still = torch.zeros(3, device=DEVICE), torch.zeros(12, device=DEVICE)
    drawn = []
    for i in range(count):
        picture, alpha, _ = view.draw(splat, person, i * 360 / count, still, black)
        drawn.append(torch.cat([picture, alpha], -1))

    def place(picture):
        """Middle of the outline and its upper edge."""
        solid = picture[..., 3] > 0.5
        columns = torch.arange(solid.shape[1], device=DEVICE, dtype=torch.float32)
        rows = solid.any(1).nonzero()
        return (solid.sum(0) * columns).sum() / solid.sum().clamp_min(1), rows[0, 0].float() if len(rows) else 0.0

    places = [place(d) for d in drawn]
    cost, offsets = torch.zeros(len(targets), count), torch.zeros(len(targets), count, 2)
    for f, target in enumerate(targets):
        x, y = place(target)
        for i, picture in enumerate(drawn):
            dx, dy = x - places[i][0], y - places[i][1]
            offsets[f, i] = torch.stack([dx, dy]).cpu()
            shifted = torch.roll(picture, (int(dy.round()), int(dx.round())), (0, 1))
            cost[f, i] = ((shifted - target).abs().sum() / target[..., 3].sum().clamp_min(1)).item()
    step = torch.arange(count)
    apart = (step[:, None] - step[None]) % count
    apart = torch.minimum(apart, count - apart).float()
    total = torch.full((count,), 1e9)
    total[0] = cost[0, 0]
    came = []
    for f in range(1, len(targets)):
        best, where = (total[:, None] + stiffness * (apart * 360 / count / 15) ** 2).min(0)
        total = best + cost[f]
        came.append(where)
    path = [int(total.argmin())]
    for where in reversed(came):
        path.append(int(where[path[-1]]))
    path.reverse()
    turns = np.degrees(np.unwrap(np.radians(np.array(path) * 360 / count)))
    return turns, np.array([offsets[f, i].tolist() for f, i in enumerate(path)])


def between(seconds, known_seconds, turns, poses):
    """Turn and pose at another moment, from the frames before and after."""
    pose = [np.interp(seconds, known_seconds, column) for column in poses.cpu().numpy().T]
    return float(np.interp(seconds, known_seconds, turns)), torch.tensor(pose, dtype=torch.float32, device=DEVICE)


def save_motion(path, camera, person, boxes, frames, turns, poses):
    info = {"camera": camera, "axis": person.axis.tolist(), "neck": person.neck.tolist(), "softness": person.softness.item(),
            "boxes": boxes, "frames": [{**row, "turn": float(t), "pose": p} for row, t, p in
                                       zip(frames.rows, turns, poses.tolist())]}
    Path(path).write_text(json.dumps(info, indent=1))


def load_motion(path):
    info = json.loads(Path(path).read_text())
    info["person"] = Person(info["axis"], info["neck"], info["softness"])
    info["seconds"] = np.array([f["seconds"] for f in info["frames"]])
    info["turns"] = np.array([f["turn"] for f in info["frames"]])
    info["poses"] = torch.tensor([f["pose"] for f in info["frames"]], device=DEVICE)
    return info
