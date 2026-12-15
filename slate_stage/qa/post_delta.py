"""Post delta gate: the compositor post must change the frame, but only a little.

    python -m slate_stage.qa.post_delta --on PNG --off PNG [--json]

With post, the corner-to-centre luma ratio is lower by ``>= 0.03`` than without, and
the mean absolute luma difference is within ``[0.3, 20.0]``. Exit 0 pass, 1 fail,
2 usage error, unreadable input or frames of different size.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

from slate_stage.qa.ssim import UsageError

MIN_RATIO_DROP = 0.03
MAD_RANGE = (0.3, 20.0)
CORNER = 0.10  # corner patch edge, fraction of the frame edge
CENTRE = 0.20  # centre patch edge, fraction of the frame edge


def _mean(luma: Image.Image, box: tuple[int, int, int, int]) -> float:
    return ImageStat.Stat(luma.crop(box)).mean[0]


def corner_centre_ratio(image: Image.Image) -> float:
    luma = image.convert("L")
    w, h = luma.size
    cw, ch = max(1, int(w * CORNER)), max(1, int(h * CORNER))
    corners = [
        (0, 0, cw, ch),
        (w - cw, 0, w, ch),
        (0, h - ch, cw, h),
        (w - cw, h - ch, w, h),
    ]
    corner = sum(_mean(luma, box) for box in corners) / 4
    mw, mh = max(1, int(w * CENTRE)), max(1, int(h * CENTRE))
    centre = _mean(luma, ((w - mw) // 2, (h - mh) // 2, (w + mw) // 2, (h + mh) // 2))
    return corner / centre if centre > 0 else float("inf")


def compare(on: Image.Image, off: Image.Image) -> dict:
    if on.size != off.size:
        raise UsageError(f"size mismatch: on {on.size} vs off {off.size}")
    ratio_on, ratio_off = corner_centre_ratio(on), corner_centre_ratio(off)
    diff = ImageChops.difference(on.convert("L"), off.convert("L"))
    mad = ImageStat.Stat(diff).mean[0]
    drop = ratio_off - ratio_on
    return {
        "ratio_on": ratio_on,
        "ratio_off": ratio_off,
        "ratio_drop": drop,
        "mean_abs_luma_diff": mad,
        "passed": drop >= MIN_RATIO_DROP and MAD_RANGE[0] <= mad <= MAD_RANGE[1],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.qa.post_delta", description=__doc__)
    parser.add_argument("--on", required=True, type=Path)
    parser.add_argument("--off", required=True, type=Path)
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        images = []
        for path in (args.on, args.off):
            try:
                image = Image.open(path)
                image.load()
            except OSError as exc:
                raise UsageError(f"cannot read {path}: {exc}") from exc
            images.append(image)
        result = compare(images[0], images[1])
    except UsageError as exc:
        print(f"post_delta: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"post_delta drop={result['ratio_drop']:.4f} "
            f"mad={result['mean_abs_luma_diff']:.3f} passed={result['passed']}"
        )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
