"""Work out where ordinary photos of a person were taken from, relative to a splat of that person.

    python tools/locate_photos.py input.ply OUT_DIR front.jpg left.jpg right.jpg
    python tools/sharpen_face.py input.ply output.ply --photos OUT_DIR/photos

Each photo needs one clearly visible face, turned at most about 50 degrees away, with the same expression
as the splat. For each one this:

  1. finds the same face landmarks in the photo and in pictures of the splat, for a first position;
  2. draws the splat from there, measures how far each part of the face is off, and corrects the camera;
  3. cuts the person out and turns the photo into the square, centred picture that sharpen_face.py needs.

The zoom comes from --fov or the photo's EXIF data. Without either it is estimated, which is less certain.
Use --ignore-exif for photos that were cropped after they were taken, and --same-zoom for photos from one camera
at one zoom, like frames of a video: one zoom that suits all of them is much more certain than one for each.
Look at OUT_DIR/check.jpg: the outline and the face of each photo must lie on those of the splat.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from splats import DEVICE, load_ply, render

VIEW = 640  # size of the pictures that are compared
SH0 = 0.28209479177387814
IRIS = 468  # landmarks from here on follow the gaze, not the head


class FaceFinder:
    """Face landmarks from MediaPipe, whose models come with the package."""

    def __init__(self):
        import mediapipe

        solutions = mediapipe.solutions
        self.detector = solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.3)
        self.mesh = solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=False,
                                                 min_detection_confidence=0.2)

    def find(self, picture, depth=False):
        """Landmarks in pixels of an RGB byte picture, or None. Looks at a crop, so that small faces work too.

        With `depth`, a third column holds their rough depth, in the same unit.
        """
        height, width = picture.shape[:2]
        found = self.detector.process(picture).detections
        boxes = [(0, 0, width, height)]
        if found:
            box = max(found, key=lambda d: d.score[0]).location_data.relative_bounding_box
            middle = ((box.xmin + box.width / 2) * width, (box.ymin + box.height / 2) * height)
            half = max(box.width * width, box.height * height)
            boxes.insert(0, (middle[0] - half, middle[1] - half, 2 * half, 2 * half))
        for x, y, w, h in boxes:
            scale = 512 / max(w, h)
            crop = cv2.warpAffine(picture, np.float32([[scale, 0, -x * scale], [0, scale, -y * scale]]), (512, 512),
                                  flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            faces = self.mesh.process(crop).multi_face_landmarks
            if faces:
                points = np.array([(p.x, p.y, p.z) for p in faces[0].landmark[:IRIS]]) * 512 / scale + [x, y, 0]
                return points if depth else points[:, :2]
        return None


class Camera:
    """A pinhole camera, world to camera, in the OpenCV convention."""

    def __init__(self, rotation, shift, focal, size):
        self.R, self.t, self.focal, self.size = np.asarray(rotation, float), np.asarray(shift, float), float(focal), size

    @property
    def K(self):
        return np.array([[self.focal, 0, self.size[0] / 2], [0, self.focal, self.size[1] / 2], [0, 0, 1]])

    @property
    def position(self):
        return -self.R.T @ self.t

    def project(self, points):
        seen = points @ self.R.T + self.t
        return seen[:, :2] / seen[:, 2:] * self.focal + np.array(self.size) / 2

    def aimed_at(self, center, fov, size):
        """A square camera at the same place that looks straight at `center`, with the same side up."""
        forward = center - self.position
        forward /= np.linalg.norm(forward)
        right = np.cross(self.R[1], forward)  # row 1 is the photo's downward direction
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(forward, right), forward])
        return Camera(R, -R @ self.position, size / 2 / math.tan(fov / 2), (size, size))

    def map_to(self, other):
        """Homography from this camera's pixels to those of another one at the same place."""
        return other.K @ other.R @ self.R.T @ np.linalg.inv(self.K)

    def c2w(self):
        """Camera-to-world matrix in the NeRF/Blender convention."""
        matrix = np.eye(4)
        matrix[:3, :3] = self.R.T @ np.diag([1, -1, -1])
        matrix[:3, 3] = self.position
        return matrix


def settings(camera):
    viewmat = np.eye(4)
    viewmat[:3, :3], viewmat[:3, 3] = camera.R, camera.t
    return (torch.tensor(viewmat, dtype=torch.float32, device=DEVICE), torch.tensor(camera.K, dtype=torch.float32, device=DEVICE),
            camera.size[0])


@torch.no_grad()
def draw(splat, camera):
    """The splat on white, and its coverage."""
    picture, alpha, _ = render(splat, *settings(camera), torch.ones(3, device=DEVICE))
    return picture.clamp(0, 1).cpu().numpy(), alpha.clamp(0, 1).cpu().numpy()[..., 0]


@torch.no_grad()
def surface(splat, camera):
    """The point on the splat's skin behind each pixel.

    The usual depth map is an average over see-through layers. For AnchorSplat that lies 7 mm below the skin.
    So the layers are made nearly opaque first, and the front of each Gaussian counts instead of its middle.
    """
    alpha = torch.sigmoid(splat["opacities"])
    visible = alpha > 0.02
    s = {k: v[visible] for k, v in splat.items()}
    position = torch.tensor(camera.position, dtype=torch.float32, device=DEVICE)
    rays = torch.nn.functional.normalize(s["means"] - position, dim=1)
    w, x, y, z = torch.nn.functional.normalize(s["quats"], dim=1).unbind(1)
    axes = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    reach = ((rays[:, None] @ axes)[:, 0] * s["scales"].exp()).norm(dim=1, keepdim=True)
    fronts = s["means"] - reach * rays
    forward, shift = torch.tensor(camera.R[2], dtype=torch.float32, device=DEVICE), float(camera.t[2])
    depths = fronts @ forward + shift
    low, high = depths.min(), depths.max()
    # The depth is drawn as if it were a colour.
    s.update(opacities=torch.logit((1 - (1 - alpha[visible]) ** 20).clamp(max=0.9999)),
             sh0=(((depths - low) / (high - low) - 0.5) / SH0)[:, None, None].expand(-1, 1, 3), shN=torch.zeros_like(s["shN"]))
    picture, cover, _ = render(s, *settings(camera), torch.zeros(3, device=DEVICE))
    depth = (picture[..., :1] / cover.clamp_min(1e-6) * (high - low) + low).cpu().numpy()
    depth = cv2.GaussianBlur(cv2.medianBlur(depth, 5), (0, 0), camera.size[0] / 200)
    # The direction comes from the pixel: a Gaussian that covers it can have its middle some way beside it.
    y, x = np.indices(depth.shape, np.float32) + 0.5
    middle = camera.size[0] / 2
    seen = np.stack([(x - middle) / camera.focal, (y - middle) / camera.focal, np.ones_like(x)], -1) * depth[..., None]
    return ((seen - camera.t) @ camera.R).astype(np.float32)


def to_bytes(picture):
    return (picture * 255).round().clip(0, 255).astype(np.uint8)


def look(center, turn, tilt, distance, fov, size=VIEW):
    """A camera that circles `center`. Z is up and turn 0 looks along +Y."""
    out = np.array([math.sin(turn) * math.cos(tilt), -math.cos(turn) * math.cos(tilt), math.sin(tilt)])
    right = np.array([math.cos(turn), math.sin(turn), 0])
    R = np.stack([right, np.cross(-out, right), -out])
    return Camera(R, -R @ (center + out * distance), size / 2 / math.tan(fov / 2), (size, size))


def sample(image, points):
    """Values of an image at pixel positions."""
    x, y = (points - 0.5).T.astype(np.float32)
    return cv2.remap(image, x[None], y[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def landmarks_in_space(splat, faces, center, turns, radius):
    """Median position of each landmark over a few views of the splat from the front, or None without a face."""
    spots = []
    for turn in turns:
        for tilt in (-0.15, 0.15):
            camera = look(center, turn, tilt, 8 * radius, 0.3)
            picture, alpha = draw(splat, camera)
            found = faces.find(to_bytes(picture))
            if found is not None and (sample(alpha, found) > 0.9).mean() > 0.8:
                spots.append(sample(surface(splat, camera), found))
    return np.median(spots, axis=0) if len(spots) > 2 else None


def find_head(splat, faces, center=None, radius=None):
    """Landmarks, middle and size of the head. Without a given middle, looks near the top of the splat."""
    points = splat["means"][torch.sigmoid(splat["opacities"]) > 0.1].cpu().numpy()
    top, bottom = np.quantile(points[:, 2], [0.999, 0.001])
    guesses = [(np.array(center, float), radius or (top - bottom) * 0.1)] if center is not None else []
    if center is None:
        for part in (0.15, 0.3, 0.6, 1.0):  # a whole person, a half-length one, a bust, a head
            half = (top - bottom) * part / 2
            near = points[points[:, 2] > top - 2 * half]
            guesses.append((np.append(np.median(near[:, :2], axis=0), top - half), half))
    best = None
    for middle, half in guesses:
        for turn in np.arange(12) * math.pi / 6:
            picture = draw(splat, look(middle, turn, 0, 8 * half, 0.4))[0]
            found = faces.find(to_bytes(picture))
            if found is None:
                continue
            # The most frontal view has the nose tip (1) halfway between the cheeks (234, 454).
            nose, left, right = found[[1, 234, 454], 0]
            if right <= left:
                continue
            score = abs((nose - left) / (right - left) - 0.5)
            if best is None or score < best[0]:
                best = (score, middle, half, turn)
        if best and best[0] < 0.2:
            break
    if best is None:
        raise SystemExit("No face found on the splat: say where it is with --center X Y Z")
    _, middle, half, turn = best
    for _ in range(3):
        marks = landmarks_in_space(splat, faces, middle, turn + np.radians([-24, -12, 0, 12, 24]), half)
        if marks is None:
            raise SystemExit("The face on the splat is too unclear to find its landmarks")
        across, up = marks[454] - marks[234], marks[10] - marks[152]  # cheek to cheek, chin to forehead
        front = np.cross(across, up)
        turn = math.atan2(front[0], -front[1])
        half = np.linalg.norm(up)  # about 0.18 m
        middle = (marks[234] + marks[454]) / 2
    return marks, middle, half


def solve(points, spots, camera, weights=None, focal_prior=None, scale=2.0):
    """The camera that puts `points` in space on `spots` in the photo. Bad matches count little."""
    weights = np.ones(len(points)) if weights is None else weights
    start = np.concatenate([Rotation.from_matrix(camera.R).as_rotvec(), camera.t, [0.0]])

    def build(x):
        return Camera(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6], camera.focal * math.exp(x[6]), camera.size)

    def error(x):
        off = (build(x).project(points) - spots) * weights[:, None]
        size = np.sqrt((off**2).sum(1) / scale**2)
        robust = off / scale * np.sqrt(2 * (np.sqrt(1 + size**2) - 1) / np.maximum(size**2, 1e-12))[:, None]
        # A known zoom is kept. A guessed one may move, held back by a prior.
        zoom = x[6] * 1e4 if focal_prior is None else (math.log(camera.focal / focal_prior) + x[6]) / 0.4
        return np.append(robust.ravel(), zoom * (1 if focal_prior is None else math.sqrt(len(points)) * 0.05))

    return build(least_squares(error, start, x_scale=np.array([0.1] * 3 + [0.05] * 3 + [0.1])).x)


def first_guess(marks, spots, focal, size, focal_prior):
    marks, spots = np.ascontiguousarray(marks), np.ascontiguousarray(spots)  # OpenCV refuses slices

    def pose(focal):
        K = Camera(np.eye(3), np.zeros(3), focal, size).K
        ok, turn, shift = cv2.solvePnP(marks, spots, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError("no camera fits the landmarks")
        return cv2.Rodrigues(turn)[0], shift[:, 0]

    try:
        R, shift = pose(focal)
    except cv2.error:  # the face takes up too small an angle: start nearer, then step back
        nearer = min(focal, 4 * np.ptp(spots, axis=0).max())
        R, shift = pose(nearer)
        shift = shift * [1, 1, focal / nearer]
    return solve(marks, spots, Camera(R, shift, focal, size), focal_prior=focal_prior, scale=size[0] / 300)


def contrast(picture, blur):
    """Brightness with the lighting taken out, so that photo and splat can be compared."""
    grey = cv2.GaussianBlur(cv2.cvtColor(picture.astype(np.float32), cv2.COLOR_RGB2GRAY), (0, 0), blur)
    wide = VIEW / 24
    flat = grey - cv2.GaussianBlur(grey, (0, 0), wide)
    strength = np.sqrt(cv2.GaussianBlur(flat**2, (0, 0), wide * 1.5)) + 0.01
    return (flat / strength / 6 + 0.5).clip(0, 1)


def warp(photo, camera, target):
    """The photo as another camera at the same place would have taken it, and where it has a picture at all."""
    H = camera.map_to(target)
    shrink = target.focal / camera.focal
    if shrink < 0.8:  # avoid jagged edges
        photo = cv2.GaussianBlur(photo, (0, 0), 0.5 / shrink)
    # Pixel centres are at half positions here and at whole ones in OpenCV.
    half = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
    H = np.linalg.inv(half) @ H @ half
    known = cv2.warpPerspective(np.ones(photo.shape[:2], np.float32), H, target.size)
    return cv2.warpPerspective(photo, H, target.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), known


def match(splat, faces, photo, camera, center, radius, blur=3.0, landmarks=True):
    """Points on the splat and where the photo shows them, from landmarks and from optical flow."""
    distance = np.linalg.norm(camera.position - center)
    aimed = camera.aimed_at(center, 2 * math.asin(min(1.15 * radius / distance, 0.9)), VIEW)
    picture, alpha = draw(splat, aimed)
    skin = surface(splat, aimed)
    seen, known = warp(photo, camera, aimed)
    inside = cv2.GaussianBlur(((alpha > 0.5) & (known > 0.99)).astype(np.float32), (0, 0), 4)[..., None]
    seen = seen * inside + picture * (1 - inside)  # the photo's background must not attract anything

    flat, flat_photo = [to_bytes(contrast(p, blur)) for p in (picture, seen)]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    there, back = flow.calc(flat, flat_photo, None), flow.calc(flat_photo, flat, None)
    solid = cv2.erode(((alpha > 0.95) & (known > 0.99)).astype(np.uint8), np.ones((9, 9))).astype(np.float32)

    def on_splat(spots):
        points = sample(skin, spots).astype(np.float64)
        return points, (sample(solid, spots) > 0.5) & (np.linalg.norm(points - center, axis=1) < radius)

    found, targets, weights = [], [], []
    # The same detector on both pictures, equally blurred, makes similar mistakes on both.
    marks = [faces.find(to_bytes(cv2.GaussianBlur(p, (0, 0), blur))) for p in (picture, seen)] if landmarks else []
    if marks and all(m is not None for m in marks):
        points, good = on_splat(marks[0])
        found.append(points[good])
        targets.append(marks[1][good])
        weights.append(np.full(good.sum(), 0.5))
    grid = np.stack(np.meshgrid(*[np.arange(4, VIEW, 8)] * 2), -1).reshape(-1, 2) + 0.5
    moved = sample(there, grid)
    points, good = on_splat(grid)
    good &= np.linalg.norm(moved + sample(back, grid + moved), axis=1) < 1.5
    if good.sum() >= 20:
        detail = sample(np.minimum(*[cv2.cornerMinEigenVal(f, 21) for f in (flat, flat_photo)]), grid)
        good &= detail > np.quantile(detail[good], 0.5)
        found.append(points[good])
        targets.append((grid + moved)[good])
        weights.append(np.ones(good.sum()))
    if sum(map(len, found)) < 20:
        raise ValueError("too little of the photo matches the splat")
    found, targets, weights = map(np.concatenate, (found, targets, weights))
    off = np.linalg.norm(aimed.project(found) - targets, axis=1)
    back_to_photo = np.linalg.inv(camera.map_to(aimed))
    spots = np.c_[targets, np.ones(len(targets))] @ back_to_photo.T
    return found, spots[:, :2] / spots[:, 2:], weights, aimed, np.median(off) * distance / aimed.focal


def locate(splat, faces, photo, focal, known_focal, marks, center, radius, rounds=8):
    """The camera of one photo, and the typical distance on the face that is still unexplained."""
    size = (photo.shape[1], photo.shape[0])
    spots = faces.find(to_bytes(photo))
    if spots is None:
        raise ValueError("no face found; it may be turned too far or too small")
    prior = None if known_focal else focal
    camera = first_guess(marks, spots, focal, size, prior)
    for i in range(rounds):
        # On a blurry face the landmarks are a few millimetres off, so they only help to get close.
        found, spots, weights, aimed, left = match(splat, faces, photo, camera, center, radius, 6 if i < 2 else 3, i < 3)
        # One pixel of the compared pictures, in pixels of the photo.
        camera = solve(found, spots, camera, weights, prior, scale=camera.focal / aimed.focal)
    return camera, left


def shared_focal(place_all, focals):
    """The one of `focals` with which all photos fit best. `place_all` gives the error of each photo for a focal."""
    totals = [sum(place_all(focal)) for focal in focals]
    return focals[int(np.argmin(totals))]


def focal_length(image, fov=None, ignore_exif=False):
    """Focal length in pixels from the width of view or EXIF, or None."""
    if fov:
        return image.width / 2 / math.tan(math.radians(fov) / 2)
    if ignore_exif:
        return None
    exif = image.getexif()
    equivalent = exif.get_ifd(0x8769).get(0xA405) or exif.get(0xA405)  # in mm, for a 36 x 24 mm picture
    return float(equivalent) / math.hypot(36, 24) * math.hypot(*image.size) if equivalent else None


def cut_out(picture, alpha, face):
    """Mask of the person: sure where the splat is solid, sure outside it, and by colour near its outline.

    `face` is the height of the face in pixels.
    """
    solid = to_bytes(alpha)
    near, far = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(round(face * part), 1) + 1,) * 2)
                 for part in (0.025, 0.05))
    mask = np.full(alpha.shape, cv2.GC_PR_BGD, np.uint8)
    mask[solid > 127] = cv2.GC_PR_FGD
    mask[cv2.erode((solid > 230).astype(np.uint8), near, borderValue=1) > 0] = cv2.GC_FGD
    mask[cv2.dilate((solid > 25).astype(np.uint8), far) == 0] = cv2.GC_BGD
    if (mask == cv2.GC_BGD).any() or (mask == cv2.GC_PR_BGD).any():
        cv2.grabCut(to_bytes(picture), mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    person = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(round(face * 0.02), 1) + 1,) * 2)
    person = cv2.morphologyEx(cv2.morphologyEx(person, cv2.MORPH_CLOSE, smooth), cv2.MORPH_OPEN, smooth)
    person[solid < 3] = 0
    outside, _ = cv2.findContours(person, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outside = [c for c in outside if cv2.contourArea(c) > 0.1 * person.sum()]  # drop specks, fill holes
    person = cv2.drawContours(np.zeros_like(person), outside, -1, 1, cv2.FILLED)
    return cv2.GaussianBlur(person.astype(np.float32), (0, 0), 1)


def match_colours(picture, mask, drawing, alpha, blur=3 / 64):
    """The photo's detail with the splat's broad colours, because the lighting is never quite the same."""
    both = (mask * alpha)[..., None]

    def broad(p):
        weight = cv2.GaussianBlur(both, (0, 0), blur * len(p))[..., None]
        return cv2.GaussianBlur(p * both, (0, 0), blur * len(p)) / np.maximum(weight, 1e-3), weight

    (theirs, weight), (ours, _) = broad(picture), broad(drawing)
    trust = (weight / 0.1).clip(0, 1)
    ratio = ((ours + 0.02) / (theirs + 0.02)).clip(0.3, 3)
    return (picture * (ratio * trust + 1 - trust)).clip(0, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splat", help="Z must be up")
    parser.add_argument("out_dir")
    parser.add_argument("photos", nargs="+", help="the front one first")
    parser.add_argument("--fov", type=float, nargs="+", metavar="DEGREES",
                        help="width of view of the photos: one number, or one per photo")
    parser.add_argument("--ignore-exif", action="store_true", help="estimate the zoom even if the photo states it")
    parser.add_argument("--same-zoom", action="store_true", help="one camera at one zoom took all photos, e.g. a video")
    parser.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"), help="middle of the head, if it is not found")
    parser.add_argument("--radius", type=float, help="with --center: about the height of the face")
    parser.add_argument("--size", type=int, default=1024, help="of the finished pictures")
    parser.add_argument("--keep-colours", action="store_true", help="do not adapt the photos to the splat's lighting")
    parser.add_argument("--max-error", type=float, default=0.02,
                        help="leave out photos whose typical error is more than this part of the face's height")
    args = parser.parse_args(argv)
    if args.fov and len(args.fov) not in (1, len(args.photos)):
        parser.error("--fov takes one number, or one per photo")
    fovs = (args.fov or [None]) * (1 if args.fov and len(args.fov) > 1 else len(args.photos))

    place(load_ply(args.splat), args.photos, args.out_dir, fovs, args.center, args.radius, args.size, args.keep_colours,
          args.max_error, args.ignore_exif, args.same_zoom)


def place(splat, photos, out_dir, fovs=None, center=None, radius=None, size=1024, keep_colours=False, max_error=0.02,
          ignore_exif=False, same_zoom=False):
    """Writes OUT_DIR/photos, their cameras and a picture to check them. Returns how many could be placed."""
    faces = FaceFinder()
    marks, center, height = find_head(splat, faces, center, radius)
    print(f"Head on the splat: middle {' '.join(f'{c:.3f}' for c in center)}, face height {height:.3f}")
    pictures = []
    for path, fov in zip(photos, fovs or [None] * len(photos)):
        image = ImageOps.exif_transpose(Image.open(path))
        rgba = np.asarray(image.convert("RGBA"), np.float32) / 255
        photo = rgba[..., :3] * rgba[..., 3:] + 1 - rgba[..., 3:]
        pictures.append((path, photo, rgba[..., 3], focal_length(image, fov, ignore_exif)))

    def attempt(photo, focal):
        """The camera and its error, or None and the problem. Without a focal length, estimates it."""
        try:
            return locate(splat, faces, photo, focal or 1.1 * max(photo.shape), focal is not None, marks, center, height)
        except ValueError as problem:
            return None, problem

    shared = None
    if same_zoom and len(pictures) > 1 and all(focal is None for *_, focal in pictures):
        if len({photo.shape for _, photo, *_ in pictures}) > 1:
            raise SystemExit("--same-zoom needs photos of the same size")
        cameras = [attempt(photo, None)[0] for _, photo, *_ in pictures]
        focals = sorted(camera.focal for camera in cameras if camera)
        if focals:
            # A photo that cannot be placed counts like a bad one.
            shared = shared_focal(lambda f: [min(left, 0.1 * height) if camera else 0.1 * height for camera, left in
                                             (attempt(photo, f) for _, photo, *_ in pictures)], focals)
            width = pictures[0][1].shape[1]
            print(f"One zoom for all photos: --fov {math.degrees(2 * math.atan(width / 2 / shared)):.1f}")
    placed = []
    for path, photo, own_alpha, focal in pictures:
        note = "zoom shared" if shared else "zoom known" if focal else "zoom estimated"
        camera, left = attempt(photo, shared or focal)
        if camera is None:
            print(f"{path}: left out, {left}")
            continue
        where = camera.position - center
        note = f"{np.linalg.norm(where):.2f} away, {note}, typical error {left / height:.1%} of the face"
        if left > max_error * height:
            print(f"{path}: left out, {note}")
            continue
        print(f"{path}: {note}")
        placed.append((path, photo, own_alpha, camera))
    if not placed:
        raise SystemExit("No photo could be placed")

    out = Path(out_dir)
    (out / "photos").mkdir(parents=True, exist_ok=True)
    frames, checks = [], []
    for i, (path, photo, own_alpha, camera) in enumerate(placed):
        distance = np.linalg.norm(camera.position - center)
        fov = 2 * math.asin(min(1.1 * height / distance, 0.9))
        aimed = camera.aimed_at(center, fov, size)
        drawing, alpha = draw(splat, aimed)
        picture, known = warp(photo, camera, aimed)
        picture, known = picture.clip(0, 1), (known > 0.99)
        if own_alpha.min() < 0.5:  # already cut out
            mask = warp(np.repeat(own_alpha[..., None], 3, 2), camera, aimed)[0][..., 0].clip(0, 1)
            picture = ((picture - (1 - mask[..., None])) / np.maximum(mask[..., None], 1e-3)).clip(0, 1)
        else:
            mask = cut_out(picture, alpha, height / distance * aimed.focal)
        if not keep_colours:
            picture = match_colours(picture, mask, drawing, alpha)
        # Parts that the photo does not show come from the splat, so that the refit leaves them alone.
        solid = ((drawing - (1 - alpha[..., None])) / np.maximum(alpha[..., None], 1e-3)).clip(0, 1)
        picture, mask = np.where(known[..., None], picture, solid), np.where(known, mask, alpha)
        name = f"photos/{i:03d}.png"
        Image.fromarray(to_bytes(np.dstack([picture, mask])), "RGBA").save(out / name)
        frames.append({"file_path": name, "transform_matrix": aimed.c2w().tolist(), "camera_angle_x": fov,
                       "source": {"file": str(path), "rotation": camera.R.tolist(), "shift": camera.t.tolist(),
                                  "focal": camera.focal, "size": camera.size}})
        shown = picture * mask[..., None] + 1 - mask[..., None]
        squares = (np.indices(mask.shape) // (size // 8)).sum(0) % 2 == 0
        checks.append(np.concatenate([cv2.resize(p.astype(np.float32), (384, 384), interpolation=cv2.INTER_AREA) for p in
                                      (drawing, shown, np.where(squares[..., None], drawing, shown))], 1))
    info = {"camera_angle_x": frames[0]["camera_angle_x"], "w": size, "h": size, "head": center.tolist(),
            "face_height": float(height), "frames": frames}
    (out / "transforms_photos.json").write_text(json.dumps(info, indent=1))
    Image.fromarray(to_bytes(np.concatenate(checks))).save(out / "check.jpg", quality=92)
    print(f"Placed {len(placed)} of {len(photos)} photos. Check {out / 'check.jpg'}: splat, photo, and both in squares")
    return len(placed)


if __name__ == "__main__":
    main()
