"""Candle flicker gate: the luma around the heaviest flame cluster must breathe, gently.

    python -m slate_stage.qa.flicker --frames-dir DIR --camera <cam> \\
        [--fps 24] [--flames cache/set_art/reliquary_v1/flames.json] [--json]

Per frame, the mean luma in a 160 px box (wide-frame px, mapped through the camera's crop)
around the heaviest flame cluster (``atmosphere_math.cluster`` of ``flames.json``). Passes
when peak-to-peak / mean is within ``[0.002, 0.25]`` and the strongest non-DC bin of a
stdlib DFT of the detrended series is at most 5.2 Hz (STYLE_GUIDE: candle flicker never
above 5.2 Hz). ``skipped`` (exit 0) when that box is not inside the frame. Exit 1 on a
fail, 2 on a usage error (no frames, unknown camera, unreadable flames or frame).

Frames are the director's ``preview%04d.png`` (any ``*.png`` when there are none).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageStat

from slate_stage.qa.ssim import UsageError
from slate_stage.sets.atmosphere_math import FLICKER_HZ_MAX, cluster
from slate_stage.sets.reliquary_math import BOXES

BOX_PX = 160
CLUSTERS = 12  # the hook's default light count
P2P_RANGE = (0.002, 0.25)
MIN_FRAMES = 8
DEFAULT_FLAMES = (
    Path(__file__).resolve().parents[2] / "cache" / "set_art" / "reliquary_v1" / "flames.json"
)
LUMA = (0.2126, 0.7152, 0.0722)


def frame_files(frames_dir: Path) -> list[Path]:
    files = sorted(frames_dir.glob("preview[0-9]*.png")) or sorted(frames_dir.glob("*.png"))
    if not files:
        raise UsageError(f"no PNG frames in {frames_dir}")
    return files


def load_flames(path: Path) -> list[tuple[float, float]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [(float(x), float(y)) for x, y in data["flames"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise UsageError(f"cannot read flames {path}: {exc}") from exc


def frame_box(camera: str, anchor, size: tuple[int, int], box_px: int = BOX_PX):
    """The wide-frame box around ``anchor`` as pixels of a ``size`` frame shot by ``camera``."""
    x0, y0, x1, _ = BOXES[camera]
    scale = size[0] / (x1 - x0)
    half = box_px / 2
    return tuple(
        (v - o) * scale
        for v, o in (
            (anchor[0] - half, x0),
            (anchor[1] - half, y0),
            (anchor[0] + half, x0),
            (anchor[1] + half, y0),
        )
    )


def box_luma(image: Image.Image, box) -> float:
    left, top, right, bottom = (round(v) for v in box)
    r, g, b = ImageStat.Stat(image.convert("RGB").crop((left, top, right, bottom))).mean
    return LUMA[0] * r + LUMA[1] * g + LUMA[2] * b


def detrend(series: list[float]) -> list[float]:
    """Subtract the least-squares line (removes the mean and any drift)."""
    n = len(series)
    mean_x = (n - 1) / 2
    mean_y = sum(series) / n
    var = sum((i - mean_x) ** 2 for i in range(n))
    slope = sum((i - mean_x) * (v - mean_y) for i, v in enumerate(series)) / var
    return [v - (mean_y + slope * (i - mean_x)) for i, v in enumerate(series)]


def strongest_bin_hz(series: list[float], fps: float) -> float:
    """Frequency of the strongest non-DC DFT bin of the detrended series (stdlib DFT)."""
    values = detrend(series)
    n = len(values)
    best_k, best = 0, -1.0
    for k in range(1, n // 2 + 1):
        w = -2 * math.pi * k / n
        re = sum(v * math.cos(w * i) for i, v in enumerate(values))
        im = sum(v * math.sin(w * i) for i, v in enumerate(values))
        power = re * re + im * im
        if power > best + 1e-9:  # strict, so a tie keeps the lower bin
            best_k, best = k, power
    return best_k * fps / n


def analyze(
    frames_dir: Path, camera: str, fps: float = 24.0, flames: Path = DEFAULT_FLAMES
) -> dict:
    """Run the gate; the result has ``skipped`` (with ``reason``) or ``passed``."""
    if camera not in BOXES:
        raise UsageError(f"unknown camera {camera!r}; expected one of {sorted(BOXES)}")
    files = frame_files(Path(frames_dir))
    anchors = cluster(load_flames(flames), CLUSTERS)
    base = {"camera": camera, "frames": len(files), "fps": fps}
    if not anchors:
        return {**base, "skipped": True, "reason": "no flame anchors"}
    x, y, weight = anchors[0]
    try:
        with Image.open(files[0]) as first:
            size = first.size
    except OSError as exc:
        raise UsageError(f"cannot read {files[0]}: {exc}") from exc
    box = frame_box(camera, (x, y), size)
    base.update(anchor=[round(x, 1), round(y, 1)], weight=weight, box=[round(v, 1) for v in box])
    if box[0] < 0 or box[1] < 0 or box[2] > size[0] or box[3] > size[1]:
        return {**base, "skipped": True, "reason": "flame box is not inside the frame"}
    if len(files) < MIN_FRAMES:
        raise UsageError(f"need at least {MIN_FRAMES} frames, found {len(files)}")
    series = []
    for path in files:
        try:
            with Image.open(path) as image:
                if image.size != size:
                    raise UsageError(f"{path} is {image.size}, expected {size}")
                series.append(box_luma(image, box))
        except OSError as exc:
            raise UsageError(f"cannot read {path}: {exc}") from exc
    mean = sum(series) / len(series)
    p2p = (max(series) - min(series)) / mean if mean > 0 else math.inf
    peak_hz = strongest_bin_hz(series, fps)
    reasons = []
    if not P2P_RANGE[0] <= p2p <= P2P_RANGE[1]:
        reasons.append(f"peak-to-peak/mean {p2p:.4f} outside {P2P_RANGE[0]}..{P2P_RANGE[1]}")
    if peak_hz > FLICKER_HZ_MAX:
        reasons.append(f"strongest bin {peak_hz:.2f} Hz above {FLICKER_HZ_MAX} Hz")
    return {
        **base,
        "mean_luma": mean,
        "p2p_ratio": p2p,
        "peak_hz": peak_hz,
        "reasons": reasons,
        "passed": not reasons,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.qa.flicker", description=__doc__)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--flames", type=Path, default=DEFAULT_FLAMES)
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        if args.fps <= 0:
            raise UsageError("--fps must be positive")
        result = analyze(args.frames_dir, args.camera, args.fps, args.flames)
    except UsageError as exc:
        print(f"flicker: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    elif result.get("skipped"):
        print(f"flicker {result['camera']} skipped: {result['reason']}")
    else:
        print(
            f"flicker {result['camera']} p2p={result['p2p_ratio']:.4f} "
            f"peak={result['peak_hz']:.2f}Hz passed={result['passed']}"
        )
    return 0 if result.get("skipped") or result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
