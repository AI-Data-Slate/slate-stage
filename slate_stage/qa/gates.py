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


SHORTS_SAFE_MARGINS = {"left": 0.05, "right": 0.14, "top": 0.08, "bottom": 0.20}


def safe_box(width: int, height: int, safe_fraction: float = 0.05, margins=None) -> list[float]:
    """``[x0, y0, x1, y1]`` of the safe area: per-side ``margins``, else a uniform inset."""
    m = margins or dict.fromkeys(("left", "right", "top", "bottom"), safe_fraction)
    return [
        width * m["left"], height * m["top"],
        width * (1 - m["right"]), height * (1 - m["bottom"]),
    ]  # fmt: skip


def check_safe_zone(
    elements,
    width: int,
    height: int,
    safe_fraction: float = 0.05,
    *,
    margins: dict[str, float] | None = None,
) -> GateResult:
    """Every overlay/element box must sit inside the safe area (uniform inset or ``margins``)."""
    res = GateResult()
    x0, y0, x1, y1 = safe_box(width, height, safe_fraction, margins)
    for b in elements:
        if not _valid_box(b):
            res.fail(f"safe_zone: '{b.label}' is not a finite positive-area box")
        elif b.x0 < x0 or b.y0 < y0 or b.x1 > x1 or b.y1 > y1:
            res.fail(
                f"safe_zone: '{b.label}' ({b.x0:.0f},{b.y0:.0f},{b.x1:.0f},{b.y1:.0f}) "
                f"outside safe box [{x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}]"
            )
    return res


def check_any_box_in_frame(boxes, width: int, height: int) -> GateResult:
    """At least one box must intersect the frame."""
    res = GateResult()
    frame = Box(0, 0, width, height, "frame")
    if not any(_intersects(b, frame) for b in boxes):
        res.fail("in_frame: no actor box intersects the frame")
    return res


def run_gates(
    image,
    boxes,
    allowed_pairs=(),
    safe_fraction: float = 0.05,
    framing: str = "wide",
    *,
    aspect: str = "16:9",
    safe_boxes=(),
) -> GateResult:
    """``aspect="9:16"`` tests ``safe_boxes`` (overlay/glass boxes) against ``SHORTS_SAFE_MARGINS``;
    the cast boxes then use the same Shorts box for bounds, and cast overlap is unchanged."""
    img = image if isinstance(image, Image.Image) else Image.open(image)
    res = check_black_frame(img)
    portrait = aspect == "9:16"
    margins = SHORTS_SAFE_MARGINS if portrait else None
    if framing == "punchin":
        res.merge(check_any_box_in_frame(boxes, img.width, img.height))
        res.merge(
            check_safe_zone(safe_boxes, img.width, img.height, safe_fraction, margins=margins)
        )
        return res
    if portrait:
        res.merge(check_safe_zone(boxes, img.width, img.height, margins=margins))
    else:
        res.merge(check_bounds(boxes, img.width, img.height, safe_fraction))
    res.merge(check_overlap(boxes, allowed_pairs))
    if portrait:  # the cast must also stay off the Glass/overlay boxes (they are not cast)
        for g in safe_boxes:
            for b in boxes:
                if _intersects(b, g) and (b.label, g.label) not in allowed_pairs:
                    res.fail(f"overlap: '{b.label}' intersects '{g.label}'")
    res.merge(check_safe_zone(safe_boxes, img.width, img.height, safe_fraction, margins=margins))
    return res


def _to_boxes(items, what: str) -> list[Box]:
    """Parse [{x0,y0,x1,y1,label}]: real numbers only (no bool/str), else ValueError."""
    if not isinstance(items, list):
        raise ValueError(f"{what}: want a list of boxes")
    out = []
    for i, d in enumerate(items):
        if not isinstance(d, dict):
            raise ValueError(f"{what}[{i}]: not an object")
        vals = []
        for k in ("x0", "y0", "x1", "y1"):
            v = d.get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{what}[{i}].{k}: not a number ({v!r})")
            try:
                f = float(v)
            except OverflowError:
                raise ValueError(f"{what}[{i}].{k}: out of range") from None
            if not math.isfinite(f):
                raise ValueError(f"{what}[{i}].{k}: not finite ({v!r})")
            vals.append(f)
        if vals[2] <= vals[0] or vals[3] <= vals[1]:
            raise ValueError(f"{what}[{i}]: reversed or zero-area box")
        label = d.get("label", "")
        if not isinstance(label, str):
            raise ValueError(f"{what}[{i}].label: not a string")
        out.append(Box(*vals, label))
    return out


def _load_boxes(path: Path) -> list[Box]:
    return _to_boxes(json.loads(path.read_text()), "boxes")


def _load_safe_boxes(path: Path) -> tuple[list[Box], list[Box]]:
    """``--safe-boxes`` -> (glass/overlay boxes, reported actor boxes). A bare list is overlays;
    a dict needs ``glass`` and/or ``actor_boxes``; ``{}`` and anything else is bad input."""
    data = json.loads(path.read_text())
    if isinstance(data, list):
        glass, actors = _to_boxes(data, "safe-boxes"), []
    elif isinstance(data, dict) and ({"glass", "actor_boxes"} & set(data)):
        glass = _to_boxes(data.get("glass", []), "glass")
        actors = _to_boxes(data.get("actor_boxes", []), "actor_boxes")
    else:
        raise ValueError("want a box list or an object with 'glass' / 'actor_boxes'")
    if not glass and not actors:
        raise ValueError("no boxes")
    return glass, actors


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Numeric QA gates")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--boxes", type=Path, help="JSON list of {x0,y0,x1,y1,label}")
    p.add_argument("--allow-overlap", default="", help="Comma-separated labels allowed to overlap")
    p.add_argument("--scene", type=Path, help="Derive boxes from scene cast (if --boxes absent)")
    p.add_argument("--t", type=float, default=0.0, help="scene time (s) for --scene boxes")
    p.add_argument("--framing", choices=("wide", "punchin"), default="wide")
    p.add_argument("--aspect", choices=("16:9", "9:16"), default="16:9")
    p.add_argument("--safe-boxes", type=Path, help="JSON {glass:[box], actor_boxes:[box]} or list")
    p.add_argument("--json", action="store_true")
    try:
        args = p.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0

    safe_boxes: list[Box] = []
    reported: list[Box] = []
    try:
        img = Image.open(args.image)
        if args.safe_boxes:
            safe_boxes, reported = _load_safe_boxes(args.safe_boxes)
        explicit = _load_boxes(args.boxes) if args.boxes else None
    except (OSError, ValueError) as exc:
        print(f"bad input: {exc}", file=sys.stderr)
        return 2
    if explicit is not None:
        boxes = explicit
    elif args.scene:
        from slate_stage.qa.geometry import actor_boxes
        from slate_stage.validate import load_scene

        scene, errors = load_scene(args.scene)
        if errors or scene is None:
            print("\n".join(errors), file=sys.stderr)
            return 2
        boxes = actor_boxes(scene, img.width, img.height, t=args.t)
    else:
        boxes = reported  # no --boxes/--scene: the reported cast boxes are the cast under test
    allow = [a for a in args.allow_overlap.split(",") if a]
    allowed_pairs = [tuple(allow)] if len(allow) == 2 else []
    res = run_gates(
        img, boxes, allowed_pairs, framing=args.framing, aspect=args.aspect, safe_boxes=safe_boxes
    )
    if args.json:
        print(json.dumps({"passed": res.passed, "reasons": res.reasons}))
    else:
        print("PASS" if res.passed else "FAIL")
        for r in res.reasons:
            print(f"  - {r}")
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
