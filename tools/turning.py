"""Shared parts for a person who turns around in front of a camera, which may move.

The splat stays in the pose of the first frame. Each other frame gets a movement of the whole person, and one of
the head on top, because people turn their head before their body. Both blend into each other along the neck.
The light stands still while the person turns, so the shading depends only on the direction from which each
point is seen. The view-dependent colours of the splat can hold exactly that.

Only the place of the person relative to the camera can be seen in a video. So the camera always stays where it was
in the first frame, and all movement goes to the person: when the camera rises, the person leans towards it. The
`way` of a frame holds the large part of this in five numbers, how far the person has turned and the camera has
risen, in degrees, and a shift in metres. The `pose` holds the small rest: turn and shift of the body, then of the
head, 3 numbers each.
"""
import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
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
    """Where the parts of the person are in the first frame: the axis to turn around, and the neck.

    `right` is the camera's right-hand direction, level. The person leans around it when the camera rises.
    """

    def __init__(self, axis, neck, softness, right=(1, 0, 0), moving_camera=False):
        self.axis, self.neck, self.softness, self.right = [
            torch.as_tensor(v, dtype=torch.float32, device=DEVICE) for v in (axis, neck, softness, right)]
        self.moving_camera = moving_camera
        # With a camera in the hand, the first guess of where the person is can be some way off.
        self.usual = torch.tensor(USUAL_MOVING if moving_camera else USUAL, device=DEVICE)

    def move(self, way, pose, means, quats):
        """Points and their rotations in one frame. A `way` of one number is only a turn."""
        way = torch.as_tensor(way, dtype=torch.float32, device=DEVICE).reshape(-1)
        share = torch.sigmoid((means[:, 2:].detach() - self.neck[2]) / self.softness)
        head = quaternion(share * pose[6:9])
        body = quaternion(torch.stack([way.new_zeros(()), way.new_zeros(()), torch.deg2rad(way[0])]))
        shift = pose[3:6]
        if len(way) > 1:
            body = times(quaternion(torch.deg2rad(way[1]) * self.right), body)
            shift = shift + way[2:]
        body = times(quaternion(pose[:3]), body)
        points = rotate(head, means - self.neck) + self.neck + share * pose[9:12]
        points = rotate(body, points - self.axis) + self.axis + shift
        moved = times(body, head)
        return points, times(moved, quats), moved

    def movement(self, way, pose):
        """Rotation (scipy) and shift (metres, around the axis) of the body in one frame."""
        way, pose = (np.asarray(torch.as_tensor(v).cpu(), dtype=float) for v in (way, pose))
        lean = Rotation.from_rotvec(np.radians(way[1]) * self.right.cpu().numpy())
        return Rotation.from_rotvec(pose[:3]) * lean * Rotation.from_euler("z", way[0], degrees=True), way[2:] + pose[3:6]

    def way_of(self, rotation, shift, near=0.0):
        """The way that comes closest to a movement of the body, and the pose for the rest: the camera's roll."""
        right = self.right.cpu().numpy().astype(float)
        up = rotation.apply([0, 0, 1])
        height = math.atan2(up @ np.cross(right, [0, 0, 1]), up[2])
        lean = Rotation.from_rotvec(height * right)
        x, y, z, w = (lean.inv() * rotation).as_quat()
        turn = math.degrees(2 * math.atan2(z, w))
        turn += 360 * round((near - turn) / 360)
        rest = rotation * (lean * Rotation.from_euler("z", turn, degrees=True)).inv()
        pose = torch.zeros(12, device=DEVICE)
        pose[:3] = torch.tensor(rest.as_rotvec(), dtype=torch.float32)
        return torch.tensor([turn, math.degrees(height), *shift], dtype=torch.float32, device=DEVICE), pose

    def settle(self, way, pose):
        """The same movement, with as much as possible of it in the way."""
        way, rest = self.way_of(*self.movement(way, pose), near=float(way[0]))
        rest[6:] = pose[6:]
        return way, rest

    def way_from(self, movement):
        """Way and pose for a known movement: a 4 x 4 matrix, relative to the camera, around the origin."""
        movement, axis = np.asarray(movement, dtype=float), self.axis.cpu().numpy()
        return self.way_of(Rotation.from_matrix(movement[:3, :3]), movement[:3, :3] @ axis + movement[:3, 3] - axis)


def averaged(picture, finer):
    """(H, W, C) with finer x finer pixels made into one."""
    return picture if finer == 1 else torch.nn.functional.avg_pool2d(picture.permute(2, 0, 1)[None], finer)[0].permute(1, 2, 0)


class View:
    """A part of the camera's picture, reduced to the wanted size.

    With `finer`, each pixel is drawn as finer x finer smaller ones and averaged, as a camera does. A splat that is
    fitted this way can hold more detail than one frame, and still looks right when it is seen larger.
    """

    def __init__(self, camera, box, height, width=None):
        self.finer = 1
        (self.x, self.y, right, bottom), focal = box, camera["focal"]
        self.box = tuple(int(v) for v in box)
        self.scale = height / (bottom - self.y)
        self.height, self.width = height, width or round((right - self.x) * self.scale)
        middle = [camera["size"][0] / 2, camera["size"][1] / 2]
        across = self.width / (right - self.x)  # nearly the same, as the width is a whole number
        self.K = torch.tensor([[focal * across, 0, (middle[0] - self.x) * across],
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

    def drawn_finer(self, finer, limit=2160):
        """The same, but drawn as much finer as asked, up to a drawing of this many pixels in height."""
        view = copy.copy(self)
        view.finer = max(1, min(finer, limit // self.height))
        return view

    def wider(self, x, y, finer=1):
        """The same with a margin on all sides, in pixels of this view, and then with finer pixels. Only for drawing."""
        view = copy.copy(self)
        view.finer = 1
        view.width, view.height, view.K = (self.width + 2 * x) * finer, (self.height + 2 * y) * finer, self.K.clone()
        view.K[0, 2] += x
        view.K[1, 2] += y
        view.K[:2] *= finer
        return view

    def draw(self, splat, person, way, pose, background):
        """Picture and coverage of the person in one frame, and gsplat's info."""
        if self.finer > 1:
            picture, alpha, info = self.wider(0, 0, self.finer).draw(splat, person, way, pose, background)
            return averaged(picture, self.finer), averaged(alpha, self.finer), info
        quats = torch.nn.functional.normalize(splat["quats"], dim=1)
        points, quats, moved = person.move(way, pose, splat["means"], quats)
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
        self.seconds = np.array([r.get("seconds", 0) for r in self.rows])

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
        """The wanted parts of all frames as bytes. `views` are lists with a View for each frame. Reads every frame once."""
        parts = [[] for _ in views]
        for i in range(len(self)):
            picture = self.read(i)
            for part, view in zip(parts, views):
                part.append((view[i].cut(picture) * 255).round().astype(np.uint8))
        return [torch.from_numpy(np.stack(part)).to(DEVICE) for part in parts]

    def box(self, margin=0.03):
        """The part of the picture that the person ever covers."""
        low, high = np.array(self.size), np.zeros(2, int)
        for i in range(len(self)):
            ys, xs = np.nonzero(self.read(i)[..., 3] > 127)
            low, high = np.minimum(low, [xs.min(), ys.min()]), np.maximum(high, [xs.max() + 1, ys.max() + 1])
        extra = round(margin * (high - low).max())
        return *np.maximum(low - extra, 0).tolist(), *np.minimum(high + extra, self.size).tolist()


def head_boxes(camera, person, head, ways, poses, size):
    """A box around the head in each frame, and all of them have the same shape. `head` is its middle and reach."""
    middle, reach = torch.tensor([head[:3]], dtype=torch.float32, device=DEVICE), head[3]
    R, shift = (torch.tensor(camera[k], dtype=torch.float32, device=DEVICE) for k in ("rotation", "shift"))
    still, boxes = torch.tensor([[1.0, 0, 0, 0]], device=DEVICE), []
    for way, pose in zip(ways, poses):
        x, y, depth = (R @ person.move(way, pose, middle, still)[0][0] + shift).tolist()
        half = min(reach / depth * camera["focal"], size[1] / 2, size[0] / 2 / 1.15)
        corner = [z / depth * camera["focal"] + n / 2 - part for z, n, part in zip((x, y), size, (1.15 * half, half))]
        w, h = round(2.3 * half), round(2 * half)
        left, top = (round(min(max(c, 0), n - part)) for c, n, part in zip(corner, size, (w, h)))
        boxes.append([left, top, left + w, top + h])
    return boxes


def head_views(camera, person, head, ways, poses, size, height, finer=1):
    """Views of the head in each frame, all with this many pixels or as many as the largest one has.

    `finer` is for pictures that have more pixels than the video.
    """
    boxes = head_boxes(camera, person, head, ways, poses, size)
    height = min(height, round(finer * max(b[3] - b[1] for b in boxes)))
    return [View(camera, box, height, round(1.15 * height)) for box in boxes]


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
USUAL_MOVING = [0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 0.3, 0.3, 0.5, 0.02, 0.02, 0.02]


@torch.no_grad()
def align(splat, person, way, pose, targets, steps=12, blurs=(0.06, 0.025, 0), head=True):
    """Improve one frame's pose until the splat looks like it. `targets` are pairs of a View and its picture.

    Each step moves every number of the pose a little to see how the picture changes, and solves for the change of
    all of them that explains the difference best (Gauss-Newton with damping). `blurs` are parts of the picture's
    height: first a blurry comparison that works from far away, then sharper ones. Returns the pose and the mean
    difference on the person.
    """
    black = torch.zeros(3, device=DEVICE)
    active = list(range(12 if head else 6))
    usual = person.usual[active]

    def seen(pose, blur):
        parts = []
        for view, target in targets:
            picture, alpha, _ = view.draw(splat, person, way, pose, black)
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
def rough_ways(splat, person, view, targets, count=72, heights=(0,), sizes=(1,), stiffness=0.005, finer=4):
    """The way of each frame, from comparing small pictures with the splat at every angle, height and distance.

    `sizes` say how large the person looks compared with the first frame, and need a 1, as `heights` need a 0. Every
    drawing is tried at every place in the picture. One frame alone can be ambiguous, so the best smooth path through
    all frames wins. It starts with the first pose. Gaussians smaller than a pixel would make the person look fatter or
    thinner, so everything is drawn `finer` and then reduced, like the frames.
    """
    black, still = torch.zeros(3, device=DEVICE), torch.zeros(12, device=DEVICE)
    R = view.viewmat[:3, :3]
    middle = R @ person.axis + view.viewmat[:3, 3]
    depth = middle[2]
    margin = (view.width // 2, view.height // 2)
    wide = view.wider(*margin, finer)
    rows, columns = wide.height // finer, wide.width // finer
    states = [(k * 360 / count, height, size) for size in sizes for height in heights for k in range(count)]
    ways = torch.zeros(len(states), 5, device=DEVICE)
    spectra, energy = [], []
    for n, (turn, height, size) in enumerate(states):
        ways[n, :2] = torch.tensor([turn, height])
        ways[n, 2:] = R.T @ (middle * (1 / size - 1))  # nearer, but at the same place in the picture
        picture = torch.cat(wide.draw(splat, person, ways[n], still, black)[:2], -1).permute(2, 0, 1)
        picture = torch.nn.functional.avg_pool2d(picture, finer)
        spectra.append(torch.fft.rfft2(picture))
        total = torch.nn.functional.pad((picture**2).sum(0).cumsum(0).cumsum(1), (1, 0, 1, 0))
        h, w = view.height, view.width
        energy.append(total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w])
    spectra, energy = torch.stack(spectra), torch.stack(energy)

    # The mean squared difference at every place at once: the squares of both, minus twice their product.
    cost, places = torch.zeros(len(targets), len(states), device=DEVICE), torch.zeros(len(targets), len(states), dtype=torch.long, device=DEVICE)
    for f, target in enumerate(targets):
        target = target.permute(2, 0, 1)
        wanted = torch.fft.rfft2(target, (rows, columns)).conj()
        for part in torch.arange(len(states), device=DEVICE).split(256):
            product = torch.fft.irfft2((spectra[part] * wanted).sum(1), (rows, columns))
            off = energy[part] + (target**2).sum() - 2 * product[:, :energy.shape[1], :energy.shape[2]]
            least, places[f, part] = off.flatten(1).min(1)
            cost[f, part] = (least.clamp_min(0) / target[3].sum().clamp_min(1)).sqrt()

    turns, rises, zooms = torch.tensor(states, device=DEVICE).T
    apart = (turns[:, None] - turns[None]).abs()
    apart = torch.minimum(apart, 360 - apart)
    effort = (apart / 15) ** 2 + ((rises[:, None] - rises[None]) / 15) ** 2 + ((zooms[:, None] / zooms[None]).log() / 0.15) ** 2
    start = next(n for n, state in enumerate(states) if state == (0, 0, 1))
    total = torch.full((len(states),), 1e9, device=DEVICE)
    total[start] = cost[0, start]
    came = []
    for f in range(1, len(targets)):
        best, where = (total[:, None] + stiffness * effort).min(0)
        total = best + cost[f]
        came.append(where)
    path = [int(total.argmin())]
    for where in reversed(came):
        path.append(int(where[path[-1]]))
    path = torch.tensor(path[::-1], device=DEVICE)

    found = ways[path]
    found[:, 0] = torch.tensor(np.degrees(np.unwrap(np.radians(found[:, 0].cpu().numpy()))), device=DEVICE)
    place = places[torch.arange(len(path), device=DEVICE), path]
    across = torch.stack([margin[0] - place % energy.shape[2], margin[1] - place // energy.shape[2]], 1).float()
    found[:, 2:] += across * (depth / zooms[path] / view.K[0, 0])[:, None] @ R[:2]  # pixels to metres
    found[0] = 0
    return found


def between(seconds, known_seconds, ways, poses):
    """Way and pose at another moment, from the frames before and after."""
    return [torch.tensor([np.interp(seconds, known_seconds, column) for column in values.cpu().numpy().T],
                         dtype=torch.float32, device=DEVICE) for values in (ways, poses)]


def save_motion(path, camera, person, whole, head, frames, ways, poses):
    """`whole` is the box around the person in all frames, `head` the middle and reach of the head, in metres."""
    info = {"camera": camera, "axis": person.axis.tolist(), "neck": person.neck.tolist(), "softness": person.softness.item(),
            "right": person.right.tolist(), "moving_camera": person.moving_camera, "whole": whole, "head": head,
            "frames": [{**row, "turn": w[0], "height": w[1], "shift": w[2:], "pose": p} for row, w, p in
                       zip(frames.rows, ways.tolist(), poses.tolist())]}
    Path(path).write_text(json.dumps(info, indent=1))


def load_motion(path):
    info = json.loads(Path(path).read_text())
    info["person"] = Person(info["axis"], info["neck"], info["softness"], info["right"], info["moving_camera"])
    info["seconds"] = np.array([f["seconds"] for f in info["frames"]])
    info["ways"] = torch.tensor([[f["turn"], f["height"], *f["shift"]] for f in info["frames"]], device=DEVICE)
    info["poses"] = torch.tensor([f["pose"] for f in info["frames"]], device=DEVICE)
    return info
