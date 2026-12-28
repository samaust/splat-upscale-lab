"""The prompts for the clips, in the words that the two LoRAs were trained with.

    python methods/multi_orbit/prompts.py orbit_3ref_caption.txt     # check that the text of ORB360 is as expected

The prompt for the orbit is made from the one for three pictures on the page of ORB360, by changing how many pictures
there are and when the camera passes them. The one for the vertical clips follows make_prompt.py on the page of
ORB360 Vertical-LoRA, which is MIT licensed.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from clip_paths import FRAMES, RATE, RISE, frame_at  # noqa: E402

NUMBERS = {4: "four", 5: "five"}


def listed(items, comma=True):
    """A, B, and C"""
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ("," if comma else "") + " and " + items[-1]


def orbit_prompt(template, turns):
    """For pictures of the person from these angles, clockwise. The first is 0: the front."""
    names = [f"<Picture {i + 1}>" for i in range(len(turns))]
    frames = [frame_at(turn) for turn in turns]
    if turns[0] != 0 or sorted(frames) != frames:
        raise ValueError("the pictures must start with the front and go around clockwise")

    def swap(text, old, new):
        if text.count(old) != 1:
            raise SystemExit(f"The prompt of ORB360 is not the expected one, no {old!r} in it")
        return text.replace(old, new)

    text = swap(template, "<Picture 1>, <Picture 2>, and <Picture 3>", listed(names))
    text = swap(text, "<Picture 1>, <Picture 2> and <Picture 3>", listed(names, comma=False))
    kept = re.search(r"(<Picture 2> \(\[Shot 1\] keyframe at )1\.708333( seconds\).*\n)<Picture 3> .*\n", text)
    if not kept:
        raise SystemExit("The prompt of ORB360 is not the expected one, it does not list its pictures")
    lines = [f"{kept[1]}{frame / RATE:.6f}{kept[2]}".replace("<Picture 2>", name)
             for frame, name in zip(frames[1:], names[1:])]
    text = swap(text, kept[0], "".join(lines))

    # The camera also passes 120 and 240 degrees in the example. They stay as milestones when there is no picture nearby.
    stops = {0: names[0], FRAMES - 1: names[0], **dict(zip(frames[1:], names[1:]))}
    if len(turns) < 3:
        stops.update({frame_at(turn): None for turn in (120, 240)})
    first = text.index("At 0.000000 seconds")
    end = text.index("\n\n", first)
    milestones = []
    for frame, name in sorted(stops.items()):
        turned = f"{360 * frame / (FRAMES - 1):.1f}".removesuffix(".0")
        line = (f"At {frame / RATE:.6f} seconds (zero-based frame {frame}), the camera has advanced {turned} degrees "
                "clockwise from its starting azimuth")
        milestones.append(line + (f"; the viewpoint corresponds to {name}." if name else "."))
    text = text[:first] + "\n".join(milestones) + text[end:]
    return swap(text, "All four milestones", f"All {NUMBERS[len(stops)]} milestones").strip()


def rise_prompt(subject, background):
    """For three pictures: where the clip starts, 90 degrees further counterclockwise, and behind."""
    words = {0: "eye level", 90: "directly above, looking down", -60: "below, looking up"}
    text = [
        f"[reference generation] ORB360V. {'An' if subject[0].lower() in 'aeiou' else 'A'} {subject} {background}, static, "
        "nothing moves. The shot starts and ends on the same eye-level view of the subject, matching the first reference "
        "image. The camera moves vertically along a single meridian around the stationary subject at constant radius: it "
        "rises to directly above the subject, comes back down to eye level, continues below the subject to look up at it, "
        "and returns to eye level. 50mm lens, subject centered, no zoom, no camera roll. The second reference image shows "
        "the subject at eye level from the side (90 degrees around), and the third from behind (180 degrees around). The "
        "video runs at 24 fps, and the camera moves at constant angular speed between these milestones."]
    for frame, height in RISE:
        end = ", the same view as frame 0." if frame == FRAMES - 1 else "."
        text.append(f"At {frame / RATE:.6f} seconds (zero-based frame {frame}), elevation "
                    f"{f'{height:+d}' if height else 0} degrees ({words[height]}){end}")
    return " ".join(text)


if __name__ == "__main__":
    caption = Path(sys.argv[1]).read_text(encoding="utf-8")
    if orbit_prompt(caption, (0, 120, 240)) != caption.strip():
        raise SystemExit("The prompt of ORB360 is not the expected one")
    print("The prompt of ORB360 is as expected")
