"""Put the scores of several characters and runs into one table, and say which method wins reliably.

    python tools/scoreboard.py outputs/scoreboard

Reads CHARACTER/run_N/scores/, as experiments/scoreboard.sh writes them, and writes scoreboard.md and scoreboard.json.

The rule was fixed before the first run. For each measure, the best method is the one with the best average. Another
method is clearly behind if, for every character, even its best run is worse than the worst run of the best method.
All others are named next to it, because the difference may be chance. That needs two runs or more.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

# name: (what it is, what it needs, uses AI, made from)
METHODS = {
    "low": ("The splat as it is", "splat", False, []),
    "low_filled": ("Gaps filled", "splat", False, ["low"]),
    "anchorsplat": ("AnchorSplat", "splat", True, ["low"]),
    "seedvr2": ("Video upscaling with SeedVR2", "splat", True, ["low"]),
    "photo1": ("1 photo", "1 photo", False, ["anchorsplat"]),
    "photo1_edgar": ("1 photo + EDGAR", "1 photo", True, ["anchorsplat"]),
    "photo1_qwen": ("1 photo + Qwen", "1 photo", True, ["anchorsplat"]),
    "photo1_qwen_edgar": ("1 photo + Qwen + EDGAR", "1 photo", True, ["photo1_qwen"]),
    "photos3": ("3 photos", "3 photos", False, ["anchorsplat"]),
    "photos3_edgar": ("3 photos + EDGAR", "3 photos", True, ["anchorsplat"]),
    "photos3_body": ("3 photos, body from SeedVR2", "3 photos", True, ["anchorsplat", "seedvr2"]),
    "seedvr2_photos3": ("3 photos, all from SeedVR2", "3 photos", True, ["seedvr2"]),
    "seedvr2_finer": ("SeedVR2, finer", "splat", True, ["low"]),
    "photos3_body_finer": ("3 photos, body from SeedVR2, finer", "3 photos", True, ["anchorsplat", "seedvr2_finer"]),
    "drawn_large": ("Drawn large while fitting", "original photos", False, []),
    "srgs": ("SRGS", "original photos", True, []),
    "splatsure": ("SplatSuRe", "original photos", True, ["swinir"]),  # the enlarged photos
    "ceiling": ("Fitted to the full-size photos", "truth", False, []),
}
# Whoever has more can also use what needs less.
SITUATIONS = {
    "Only the splat": ["splat"],
    "The splat and 1 sharp photo": ["splat", "1 photo"],
    "The splat and 3 sharp photos": ["splat", "1 photo", "3 photos"],
    "The original small photos": ["splat", "original photos"],
}
# name: (title, where from, higher is better, decimals)
MEASURES = {
    "likeness": ("Likeness", None, True, 3),
    "face_lpips": ("Face LPIPS", ("face", "lpips"), False, 3),
    "body_lpips": ("Body LPIPS", ("test", "lpips"), False, 3),
    "face_texture": ("Face texture", ("face", "texture"), True, 3),
    "body_texture": ("Body texture", ("test", "texture"), True, 3),
    "face_psnr": ("Face PSNR", ("face", "psnr"), True, 2),
    "body_psnr": ("Body PSNR", ("test", "psnr"), True, 2),
}
DECIDING = ["likeness", "face_lpips", "body_lpips"]  # PSNR is left out: it rewards blur. Texture came later


def read(root):
    """{method: {measure: {character: {run: score}}}} and {method: [seconds]}."""
    scores, seconds = {}, {}
    for folder in sorted(Path(root).glob("*/run_*")):
        character, run = folder.parent.name, folder.name
        for path in (folder / "seconds").glob("*"):
            seconds.setdefault(path.name, []).append(int(path.read_text()))
        if not (folder / "scores/likeness.json").is_file():
            continue
        likeness = json.loads((folder / "scores/likeness.json").read_text())
        for method, sets in json.loads((folder / "scores/scores.json").read_text()).items():
            for measure, (_, source, *_) in MEASURES.items():
                value = mean(sets[source[0]][source[1]]) if source else likeness[method]
                scores.setdefault(method, {}).setdefault(measure, {}).setdefault(character, {})[run] = value
    return scores, seconds


def places(scores):
    """Every (character, run) that any method has."""
    return {(c, r) for of in scores.values() for c, runs in of["likeness"].items() for r in runs}


def complete(scores):
    """The methods that have a score everywhere. Averages of the others would come from other people."""
    everywhere = places(scores)
    return [m for m in METHODS if m in scores and places({m: scores[m]}) == everywhere]


def average(of):
    """Every character counts the same."""
    return mean(mean(runs.values()) for runs in of.values())


def chance(of):
    """How far the runs of one character are apart, on average. None if there is only one run."""
    gaps = [max(runs.values()) - min(runs.values()) for runs in of.values() if len(runs) > 1]
    return mean(gaps) if gaps else None


def clearly_better(a, b, higher):
    """Whether the worst run of `a` beats the best run of `b` for every character."""
    sign = 1 if higher else -1
    return all(len(a[c]) > 1 and len(b[c]) > 1 and
               min(sign * v for v in a[c].values()) > max(sign * v for v in b[c].values()) for c in a)


def winners(scores):
    """One row for each situation and deciding measure: the best method, and those that are not clearly behind."""
    rows = []
    for situation, kinds in SITUATIONS.items():
        methods = [m for m in complete(scores) if METHODS[m][1] in kinds]
        if not methods:
            continue
        for measure in DECIDING:
            higher = MEASURES[measure][2]
            order = sorted(methods, key=lambda m: average(scores[m][measure]), reverse=higher)
            best = order[0]
            close = [m for m in order[1:] if not clearly_better(scores[best][measure], scores[m][measure], higher)]
            rows.append({"situation": situation, "measure": measure, "best": best, "close": close,
                         "score": average(scores[best][measure])})
    return rows


def minutes(method, seconds):
    """With everything that has to be made first, but without the splat to improve."""
    needed, waiting = set(), [method]
    while waiting:
        step = waiting.pop()
        if step == "low" or step in needed:
            continue
        needed.add(step)
        waiting += METHODS[step][3] if step in METHODS else []
    if not needed <= seconds.keys():
        return None
    return sum(mean(seconds[step]) for step in needed) / 60


def row(cells):
    return "| " + " | ".join(cells) + " |"


def report(scores, seconds):
    methods, everywhere = complete(scores), places(scores)
    characters = sorted({c for c, _ in everywhere})
    runs = sorted({r for _, r in everywhere})
    lines = [f"{len(characters)} characters ({', '.join(characters)}), {len(everywhere)} runs in all.", ""]
    arrows = [f"{title} {'↑' if higher else '↓'}" for title, _, higher, _ in MEASURES.values()]
    lines += [row(["Needs", "Method", "AI", *arrows, "Minutes"]), "| --- | --- | --- |" + " ---: |" * (len(arrows) + 1)]
    for method in methods:
        title, needs, ai, _ = METHODS[method]
        cells = []
        for measure, (_, _, _, digits) in MEASURES.items():
            spread = chance(scores[method][measure])
            cells.append(f"{average(scores[method][measure]):.{digits}f}" + (f" ± {spread:.{digits}f}" if spread is not None else ""))
        time = minutes(method, seconds)
        lines.append(row([needs, title, "yes" if ai else "no", *cells, "" if time is None else f"{time:.0f}"]))
    lines += ["", "± is how far two runs for the same character are apart, on average. The minutes include what has to be made "
              "first, except the splat to improve. Jobs that ran side by side took longer than they would alone.", ""]
    left_out = [METHODS[m][0] for m in METHODS if m in scores and m not in methods]
    if left_out:
        lines += [f"Not finished everywhere, so left out: {', '.join(left_out)}.", ""]

    lines += ["## Which method wins", "", row(["You have", "Measure", "Best", "Not clearly behind"]), "| --- | --- | --- | --- |"]
    for r in winners(scores):
        title, _, _, digits = MEASURES[r["measure"]]
        lines.append(row([r["situation"], title, f"{METHODS[r['best']][0]} ({r['score']:.{digits}f})",
                          ", ".join(METHODS[m][0] for m in r["close"]) or "none"]))
    lines += ["", "A method is clearly behind if, for every character, even its best run is worse than the worst run of the best "
              "method." + ("" if len(runs) > 1 else " With one run, nothing is clear."), ""]

    for measure in DECIDING:
        title, _, higher, digits = MEASURES[measure]
        lines += [f"## {title} for each character {'↑' if higher else '↓'}", "", row(["Method", *characters]),
                  "| --- |" + " ---: |" * len(characters)]
        for method in methods:
            lines.append(row([METHODS[method][0], *(
                ", ".join(f"{v:.{digits}f}" for _, v in sorted(scores[method][measure][c].items())) for c in characters)]))
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    scores, seconds = read(args.root)
    if not scores:
        parser.error(f"No scores in {args.root}")
    text = report(scores, seconds)
    (args.root / "scoreboard.md").write_text(text)
    (args.root / "scoreboard.json").write_text(json.dumps({"scores": scores, "seconds": seconds, "winners": winners(scores)}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
