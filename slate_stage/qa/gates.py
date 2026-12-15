"""Numeric QA gates that need no vision model.

CLI: python -m slate_stage.qa.gates --image frame.png --boxes boxes.json
     [--allow-overlap a,b] [--scene scene.yaml] [--t SECONDS]
     [--framing wide|punchin] [--json]
Exit 0 = pass, 1 = fail (reasons printed), 2 = bad input.

``--framing punchin`` (torsos crop at the frame edge, hosts may stand in front of each other) runs
the black-frame check and needs at least one box in frame; it skips bounds and overlap.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

try:
    from PIL import Image, ImageStat
except ImportError:  # pragma: no cover - Blender embedded Python has no Pillow
    Image = None  # type: ignore[assignment]
    ImageStat = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    label: str = ""


@dataclass
class GateResult:
    passed: bool = True
    reasons: list[str] = field(default_factory=list)

    def fail(self, reason: str) -> None:
        self.passed = False
        self.reasons.append(reason)

    def merge(self, other: GateResult) -> None:
        self.passed = self.passed and other.passed
        self.reasons.extend(other.reasons)


def check_bounds(boxes, width: int, height: int, safe_fraction: float = 0.05) -> GateResult:
    """Every box must lie inside the frame minus a safe-area margin."""
    res = GateResult()
    mx, my = width * safe_fraction, height * safe_fraction
    for b in boxes:
        if not _valid_box(b):
            res.fail(f"bounds: '{b.label}' is not a finite positive-area box")
            continue
        if b.x0 < mx or b.y0 < my or b.x1 > width - mx or b.y1 > height - my:
            res.fail(
                f"bounds: '{b.label}' ({b.x0:.0f},{b.y0:.0f},{b.x1:.0f},{b.y1:.0f}) "
                f"outside safe area [{mx:.0f},{my:.0f},{width - mx:.0f},{height - my:.0f}]"
            )
    return res


def _valid_box(b: Box) -> bool:
    """Finite coordinates and strictly positive area."""
    return all(map(math.isfinite, (b.x0, b.y0, b.x1, b.y1))) and b.x1 > b.x0 and b.y1 > b.y0


def _intersects(a: Box, b: Box) -> bool:
    """True only for a positive-area overlap of two valid boxes (touching edges, zero-area or
    non-finite boxes never intersect)."""
    if not (_valid_box(a) and _valid_box(b)):
        return False
    return min(a.x1, b.x1) - max(a.x0, b.x0) > 0 and min(a.y1, b.y1) - max(a.y0, b.y0) > 0


def check_overlap(boxes, allowed_pairs=()) -> GateResult:
    """No two boxes may intersect unless their label pair is allowed."""
    res = GateResult()
    allowed = {frozenset(p) for p in allowed_pairs}
    for a, b in combinations(boxes, 2):
        if _intersects(a, b) and frozenset((a.label, b.label)) not in allowed:
            res.fail(f"overlap: '{a.label}' intersects '{b.label}'")
    return res


def check_black_frame(image, threshold: float = 8.0, min_luma_std: float = 2.0) -> GateResult:
    """Fail on black/empty frames (low mean luma or almost no variation)."""
    res = GateResult()
    img = image if isinstance(image, Image.Image) else Image.open(image)
    stat = ImageStat.Stat(img.convert("L"))
    mean, std = stat.mean[0], stat.stddev[0]
    if mean < threshold:
        res.fail(f"black: mean luma {mean:.1f} < {threshold}")
    if std < min_luma_std:
        res.fail(f"empty: luma std {std:.2f} < {min_luma_std}")
    return res


def check_safe_zone(elements, width: int, height: int, safe_fraction: float = 0.05) -> GateResult:
    """Text/overlay safe-zone check. Stub: informational pass.

    TODO: once overlays exist, reuse check_bounds on overlay boxes with
    platform-specific safe fractions (e.g. Shorts UI zones).
    """
    return GateResult(True, [])


def check_any_box_in_frame(boxes, width: int, height: int) -> GateResult:
    """At least one box must intersect the frame."""
    res = GateResult()
    frame = Box(0, 0, width, height, "frame")
    if not any(_intersects(b, frame) for b in boxes):
        res.fail("in_frame: no actor box intersects the frame")
    return res


def run_gates(
    image, boxes, allowed_pairs=(), safe_fraction: float = 0.05, framing: str = "wide"
) -> GateResult:
    img = image if isinstance(image, Image.Image) else Image.open(image)
    res = check_black_frame(img)
    if framing == "punchin":
        res.merge(check_any_box_in_frame(boxes, img.width, img.height))
        return res
    res.merge(check_bounds(boxes, img.width, img.height, safe_fraction))
    res.merge(check_overlap(boxes, allowed_pairs))
    res.merge(check_safe_zone([], img.width, img.height, safe_fraction))
    return res


def _load_boxes(path: Path) -> list[Box]:
    data = json.loads(path.read_text())
    return [Box(d["x0"], d["y0"], d["x1"], d["y1"], d.get("label", "")) for d in data]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Numeric QA gates")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--boxes", type=Path, help="JSON list of {x0,y0,x1,y1,label}")
    p.add_argument("--allow-overlap", default="", help="Comma-separated labels allowed to overlap")
    p.add_argument("--scene", type=Path, help="Derive boxes from scene cast (if --boxes absent)")
    p.add_argument("--t", type=float, default=0.0, help="scene time (s) for --scene boxes")
    p.add_argument("--framing", choices=("wide", "punchin"), default="wide")
    p.add_argument("--json", action="store_true")
    try:
        args = p.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0

    img = Image.open(args.image)
    if args.boxes:
        boxes = _load_boxes(args.boxes)
    elif args.scene:
        from slate_stage.qa.geometry import actor_boxes
        from slate_stage.validate import load_scene

        scene, errors = load_scene(args.scene)
        if errors or scene is None:
            print("\n".join(errors), file=sys.stderr)
            return 2
        boxes = actor_boxes(scene, img.width, img.height, t=args.t)
    else:
        boxes = []
    allow = [a for a in args.allow_overlap.split(",") if a]
    allowed_pairs = [tuple(allow)] if len(allow) == 2 else []
    res = run_gates(img, boxes, allowed_pairs, framing=args.framing)
    if args.json:
        print(json.dumps({"passed": res.passed, "reasons": res.reasons}))
    else:
        print("PASS" if res.passed else "FAIL")
        for r in res.reasons:
            print(f"  - {r}")
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
