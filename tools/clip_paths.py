"""The planned camera paths of the clips in methods/multi_orbit, without any dependency.

One orbit goes around the person clockwise, seen from above, at the height of the middle of the body. Four more
clips start from it at 0, 90, 180 and 270 degrees. Each goes up until it looks straight down, back, down to 60 degrees
below, and back. The person looks along -Y, Z is up, and the first picture shows the front.
"""
import math

FRAMES, RATE = 124, 24
RISE = ((0, 0), (37, 90), (74, 0), (98, -60), (123, 0))  # frame and height, as the LoRA was trained
STARTS = (0, 90, 180, 270)
CLIPS = ("orbit",) + tuple(f"rise_{start:03d}" for start in STARTS)


def frame_at(turn):
    """The frame of the orbit that is nearest to so many degrees."""
    return round(turn / 360 * (FRAMES - 1))


def planned(clip, frame):
    """Degrees that the camera has gone around, clockwise, and its height in degrees."""
    if clip == "orbit":
        return 360 * frame / (FRAMES - 1), 0.0
    turn = 360 * frame_at(int(clip.split("_")[1])) / (FRAMES - 1)
    for (a, low), (b, high) in zip(RISE, RISE[1:]):
        if a <= frame <= b:
            return turn, low + (high - low) * (frame - a) / (b - a)
    raise ValueError(f"A clip has no frame {frame}")


def direction(turn, height):
    """From the person to the camera."""
    turn, height = math.radians(turn), math.radians(height)
    return -math.sin(turn) * math.cos(height), -math.cos(turn) * math.cos(height), math.sin(height)


def camera_axes(turn, height):
    """Right, down and forward of a camera without roll that looks at the person. Also works straight above."""
    a, h = math.radians(turn), math.radians(height)
    right = (math.cos(a), -math.sin(a), 0.0)
    forward = tuple(-v for v in direction(turn, height))
    down = (-math.sin(a) * math.sin(h), -math.cos(a) * math.sin(h), -math.cos(h))
    return right, down, forward


def apart(one, other):
    """Degrees between two directions, each given as turn and height."""
    dot = sum(a * b for a, b in zip(direction(*one), direction(*other)))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))
