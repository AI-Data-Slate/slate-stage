"""Plate parity: a rendered set frame against the ungraded plate crop of its camera.

    python -m slate_stage.qa.plate_parity --frame PNG --camera <cam> \\
        [--plate cache/set_art/reliquary_v1/plate.png] [--min 0.85] [--ratio 0.90,1.10] \\
        [--mask-glass] [--json]

The reference is the plate cropped by the camera's aired box (``box * plate_w / 1920``;
no blur, no dim, rows beyond the plate are black), compared with the frame at 480x270
with ``qa.ssim``. ``--mask-glass`` blacks out the projected glass rect on both sides.
Exit 0 pass, 1 fail, 2 usage error or unreadable input (as ``qa.ssim``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image

from slate_stage.qa.ssim import UsageError, ssim_luma
from slate_stage.sets.reliquary_math import BOXES, FRAME_H, FRAME_W, GLASS_BOX

CELL = (480, 270)
DEFAULT_PLATE = (
    Path(__file__).resolve().parents[2] / "cache" / "set_art" / "reliquary_v1" / "plate.png"
)


def plate_crop(plate: Image.Image, box, size: tuple[int, int] = CELL) -> Image.Image:
    """The plate cropped by a 1920x1080 frame-px ``box``, resized to ``size`` (black beyond it)."""
    k = plate.width / FRAME_W
    canvas = Image.new("RGB", (plate.width, math.ceil(FRAME_H * k - 1e-6)), (0, 0, 0))
    canvas.paste(plate.convert("RGB"), (0, 0))
    x0, y0, x1, y1 = (v * k for v in box)
    scaled = (x0, y0, min(x1, canvas.width), min(y1, canvas.height))
    return canvas.resize(size, Image.Resampling.LANCZOS, box=scaled)


def glass_rect_in_camera(camera: str, size: tuple[int, int] = CELL) -> tuple[int, int, int, int]:
    """The wide-frame glass rect as it projects under the camera's crop, in ``size`` px."""
    x0, y0, x1, _ = BOXES[camera]
    scale = FRAME_W / (x1 - x0) * size[0] / FRAME_W
    gx0, gy0, gx1, gy1 = GLASS_BOX
    return (
        round((gx0 - x0) * scale),
        round((gy0 - y0) * scale),
        round((gx1 - x0) * scale),
        round((gy1 - y0) * scale),
    )


def _blank(image: Image.Image, rect) -> None:
    left, top, right, bottom = (
        max(rect[0], 0),
        max(rect[1], 0),
        min(rect[2], image.width),
        min(rect[3], image.height),
    )
    if right > left and bottom > top:
        image.paste((0, 0, 0), (left, top, right, bottom))


def luma_plane(image: Image.Image) -> list[list[float]]:
    w, h = image.size
    data = image.convert("RGB").tobytes()
    r, g, b = data[0::3], data[1::3], data[2::3]
    return [
        [0.2126 * r[i] + 0.7152 * g[i] + 0.0722 * b[i] for i in range(row * w, (row + 1) * w)]
        for row in range(h)
    ]


def mean_luma(plane: list[list[float]]) -> float:
    return sum(sum(row) for row in plane) / (len(plane) * len(plane[0]))


def compare(
    frame: Image.Image,
    plate: Image.Image,
    camera: str,
    min_ssim: float = 0.85,
    ratio: tuple[float, float] = (0.90, 1.10),
    mask_glass: bool = False,
) -> dict:
    if camera not in BOXES:
        raise UsageError(f"unknown camera {camera!r}; expected one of {sorted(BOXES)}")
    a = frame.convert("RGB").resize(CELL, Image.Resampling.LANCZOS)
    b = plate_crop(plate, BOXES[camera])
    if mask_glass:
        rect = glass_rect_in_camera(camera)
        _blank(a, rect)
        _blank(b, rect)
    la, lb = luma_plane(a), luma_plane(b)
    score = ssim_luma(la, lb)
    luma_frame, luma_plate = mean_luma(la), mean_luma(lb)
    value = luma_frame / luma_plate if luma_plate > 0 else math.inf
    return {
        "camera": camera,
        "ssim": score,
        "mean_luma_frame": luma_frame,
        "mean_luma_plate": luma_plate,
        "mean_luma_ratio": value,
        "passed": score >= min_ssim and ratio[0] <= value <= ratio[1],
    }


def parse_ratio(text: str) -> tuple[float, float]:
    try:
        lo, hi = (float(p) for p in text.split(","))
    except ValueError as exc:
        raise UsageError(f"bad --ratio {text!r}; expected LO,HI") from exc
    if lo > hi:
        raise UsageError(f"bad --ratio {text!r}; LO exceeds HI")
    return lo, hi


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.qa.plate_parity", description=__doc__)
    parser.add_argument("--frame", required=True, type=Path)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--plate", type=Path, default=DEFAULT_PLATE)
    parser.add_argument("--min", dest="min_ssim", type=float, default=0.85)
    parser.add_argument("--ratio", default="0.90,1.10")
    parser.add_argument("--mask-glass", action="store_true")
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        ratio = parse_ratio(args.ratio)
        images = []
        for path in (args.frame, args.plate):
            try:
                images.append(Image.open(path))
            except OSError as exc:
                raise UsageError(f"cannot read {path}: {exc}") from exc
        result = compare(images[0], images[1], args.camera, args.min_ssim, ratio, args.mask_glass)
    except UsageError as exc:
        print(f"plate_parity: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"plate_parity {result['camera']} ssim={result['ssim']:.4f} "
            f"luma_ratio={result['mean_luma_ratio']:.4f} passed={result['passed']}"
        )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
