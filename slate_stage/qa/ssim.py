"""Frame-sequence SSIM (stdlib + Pillow).

    python -m slate_stage.qa.ssim --ref DIR --test DIR --frames 1,9,17 \
        [--pattern 'frame{:04d}.png'] [--min 0.97] [--json]

Luma ``Y = 0.2126 R + 0.7152 G + 0.0722 B``, non-overlapping 8x8 windows,
``K1 = 0.01``, ``K2 = 0.03``, ``L = 255``; the score is the mean over windows,
then over frames. Exit 0 at or above ``--min``, 1 below, 2 on usage errors or a
missing / mismatched frame.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

WIN = 8
L = 255.0
C1 = (0.01 * L) ** 2
C2 = (0.03 * L) ** 2


class UsageError(Exception):
    """Bad arguments, a missing frame or mismatched frame sizes."""


def load_luma(path: Path) -> list[list[float]]:
    try:
        img = Image.open(path).convert("RGB")
    except OSError as exc:
        raise UsageError(f"cannot read {path}: {exc}") from exc
    w, h = img.size
    data = img.tobytes()
    r, g, b = data[0::3], data[1::3], data[2::3]
    return [
        [
            0.2126 * r[i] + 0.7152 * g[i] + 0.0722 * b[i]
            for i in range(row * w, (row + 1) * w)
        ]
        for row in range(h)
    ]


def ssim_luma(a: list[list[float]], b: list[list[float]]) -> float:
    """Mean SSIM over non-overlapping 8x8 windows of two luma planes."""
    h, w = len(a), len(a[0])
    if (len(b), len(b[0])) != (h, w):
        raise UsageError("frame sizes differ")
    n = WIN * WIN
    total = 0.0
    count = 0
    for y0 in range(0, h - WIN + 1, WIN):
        rows_a, rows_b = a[y0 : y0 + WIN], b[y0 : y0 + WIN]
        for x0 in range(0, w - WIN + 1, WIN):
            sx = sy = sxx = syy = sxy = 0.0
            for ra, rb in zip(rows_a, rows_b, strict=True):
                xs, ys = ra[x0 : x0 + WIN], rb[x0 : x0 + WIN]
                sx += sum(xs)
                sy += sum(ys)
                sxx += sum(v * v for v in xs)
                syy += sum(v * v for v in ys)
                sxy += sum(p * q for p, q in zip(xs, ys, strict=True))
            mx, my = sx / n, sy / n
            vx, vy = sxx / n - mx * mx, syy / n - my * my
            cov = sxy / n - mx * my
            total += ((2 * mx * my + C1) * (2 * cov + C2)) / (
                (mx * mx + my * my + C1) * (vx + vy + C2)
            )
            count += 1
    if not count:
        raise UsageError("frames smaller than one 8x8 window")
    return total / count


def compare(ref: Path, test: Path, frames: list[int], pattern: str = "frame{:04d}.png") -> dict:
    scores: dict[str, float] = {}
    for n in frames:
        name = pattern.format(n)
        paths = (Path(ref) / name, Path(test) / name)
        for p in paths:
            if not p.is_file():
                raise UsageError(f"missing frame: {p}")
        scores[str(n)] = ssim_luma(load_luma(paths[0]), load_luma(paths[1]))
    values = list(scores.values())
    return {"mean": sum(values) / len(values), "worst": min(values), "frames": scores}


def parse_frames(text: str) -> list[int]:
    try:
        frames = [int(p) for p in text.split(",") if p.strip()]
    except ValueError as exc:
        raise UsageError(f"bad --frames {text!r}") from exc
    if not frames:
        raise UsageError("--frames is empty")
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.qa.ssim", description=__doc__)
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--pattern", default="frame{:04d}.png")
    parser.add_argument("--min", dest="threshold", type=float, default=0.97)
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        result = compare(args.ref, args.test, parse_frames(args.frames), args.pattern)
    except (UsageError, IndexError, ValueError) as exc:
        print(f"ssim: {exc}", file=sys.stderr)
        return 2
    passed = result["mean"] >= args.threshold
    result.update(threshold=args.threshold, passed=passed)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"ssim mean={result['mean']:.4f} worst={result['worst']:.4f} passed={passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
