"""Glass gate: the CRT glass of a set frame must be lit and green.

    python -m slate_stage.qa.glass --frame PNG --camera <cam> [--tone green|receipt] [--json]

Inside the projected glass rect (inset 5 %), mean luma ``>= 40`` and mean G
``>= 1.2x`` mean R and mean B. ``--tone receipt`` (emerald glass carrying bone and amber text
lines) instead needs mean G ``>= 1.15x`` mean B and ``>= 0.85x`` mean R; dark, neutral grey and
magenta glass still fail. ``skipped`` (exit 0) when under 10 % of the glass is
in frame. Exit 0 pass or skipped, 1 fail, 2 usage error or unreadable input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageStat

from slate_stage.qa.ssim import UsageError
from slate_stage.sets.reliquary_math import (
    BOXES,
    PORTRAIT_H,
    PORTRAIT_W,
    glass_rect_for_set,
    portrait_glass_rect_in_frame,
)

PORTRAIT_CAMERA = "portrait_wide"  # the 9:16 Shorts frame; glass rect from reliquary_math

MIN_LUMA = 40.0
MIN_GREEN_RATIO = 1.2
MIN_VISIBLE = 0.10
TONES = ("green", "receipt", "image")
RECEIPT_G_OVER_B = 1.15
RECEIPT_G_OVER_R = 0.85
INSET = 0.05


def _rect(
    camera: str, size: tuple[int, int], set_ref: str | None = None
) -> tuple[float, float, float, float]:
    if camera == PORTRAIT_CAMERA:
        px0, py0, px1, py1 = portrait_glass_rect_in_frame()
        kx, ky = size[0] / PORTRAIT_W, size[1] / PORTRAIT_H
        return px0 * kx, py0 * ky, px1 * kx, py1 * ky
    x0, y0, x1, y1 = glass_rect_for_set(set_ref, camera, size)
    return float(x0), float(y0), float(x1), float(y1)


def check(
    frame: Image.Image,
    camera: str,
    tone: str = "green",
    *,
    require_visible: bool = False,
    set_ref: str | None = None,
) -> dict:
    if tone not in TONES:
        raise UsageError(f"unknown tone {tone!r}; expected one of {list(TONES)}")
    if camera not in BOXES and camera != PORTRAIT_CAMERA:
        known = sorted([*BOXES, PORTRAIT_CAMERA])
        raise UsageError(f"unknown camera {camera!r}; expected one of {known}")
    rect = _rect(camera, frame.size, set_ref)
    width, height = rect[2] - rect[0], rect[3] - rect[1]
    area = width * height
    clipped = (
        max(rect[0], 0.0),
        max(rect[1], 0.0),
        min(rect[2], frame.width),
        min(rect[3], frame.height),
    )
    seen = max(clipped[2] - clipped[0], 0.0) * max(clipped[3] - clipped[1], 0.0)
    visible = seen / area if area > 0 else 0.0
    result: dict = {"camera": camera, "visible_fraction": visible, "rect": list(rect)}
    if visible < MIN_VISIBLE:
        result.update(skipped=True, passed=not require_visible)
        return result
    inner = (
        max(rect[0] + INSET * width, 0.0),
        max(rect[1] + INSET * height, 0.0),
        min(rect[2] - INSET * width, frame.width),
        min(rect[3] - INSET * height, frame.height),
    )
    box = (
        int(inner[0]),
        int(inner[1]),
        max(int(inner[2]), int(inner[0]) + 1),
        max(int(inner[3]), int(inner[1]) + 1),
    )
    mean_r, mean_g, mean_b = ImageStat.Stat(frame.convert("RGB").crop(box)).mean
    luma = 0.2126 * mean_r + 0.7152 * mean_g + 0.0722 * mean_b
    if tone == "image":
        green_ok = not (mean_r > 1.3 * mean_g and mean_b > 1.3 * mean_g)
    elif tone == "receipt":
        green_ok = mean_g >= RECEIPT_G_OVER_B * mean_b and mean_g >= RECEIPT_G_OVER_R * mean_r
    else:
        green_ok = mean_g >= MIN_GREEN_RATIO * mean_r and mean_g >= MIN_GREEN_RATIO * mean_b
    result.update(
        skipped=False,
        mean_luma=luma,
        mean_r=mean_r,
        mean_g=mean_g,
        mean_b=mean_b,
        passed=luma >= MIN_LUMA and green_ok,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.qa.glass", description=__doc__)
    parser.add_argument("--frame", required=True, type=Path)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--tone", default="green", help="green (default), receipt or image")
    parser.add_argument(
        "--require-visible", action="store_true", help="fail when glass is off-screen"
    )
    parser.add_argument("--set-ref", default=None, help="set that rendered the frame")
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        try:
            frame = Image.open(args.frame)
            frame.load()
        except OSError as exc:
            raise UsageError(f"cannot read {args.frame}: {exc}") from exc
        result = check(
            frame,
            args.camera,
            args.tone,
            require_visible=args.require_visible,
            set_ref=args.set_ref,
        )
    except UsageError as exc:
        print(f"glass: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    elif result["skipped"]:
        print(f"glass {result['camera']} skipped (visible {result['visible_fraction']:.2f})")
    else:
        print(
            f"glass {result['camera']} luma={result['mean_luma']:.1f} "
            f"rgb=({result['mean_r']:.1f},{result['mean_g']:.1f},{result['mean_b']:.1f}) "
            f"passed={result['passed']}"
        )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
