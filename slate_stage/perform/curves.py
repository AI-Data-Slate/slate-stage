"""Deterministic frame-quantised curve construction for performance.json.

No RNG: idle motion is a fixed sine over frame numbers; per-actor phase is derived
from a stable string hash so two runs are byte-identical.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

Key = tuple[int, float]


def phase(actor: str) -> float:
    """Stable per-actor phase in [0, 2pi)."""
    h = 0
    for char in actor:
        h = (h * 31 + ord(char)) & 0xFFFF
    return (h % 6283) / 1000.0


def frame_at(time_s: float, fps: int, lead_s: float) -> int:
    """Video frame index for a scene-audio time (scene time + lead)."""
    return max(0, int(math.floor((time_s + lead_s) * fps + 0.5)))


def envelope_value(
    t: float, spans: Iterable[tuple[float, float, float]], attack: float, release: float
) -> float:
    """Envelope from (start, end, peak) spans with linear attack/release."""
    value = 0.0
    for start, end, peak in spans:
        if t < start or t > end:
            continue
        a = min(peak, peak * (t - start) / attack) if attack > 0 else peak
        r = min(peak, peak * (end - t) / release) if release > 0 else peak
        value = max(value, min(a, r))
    return max(0.0, value)


def key_at(keys: dict[int, float], frame: int, value: float) -> None:
    """Set a key at `frame` (later writes win: onsets carry their target value)."""
    keys[frame] = value


def ease_to(
    keys: dict[int, float],
    frame: int,
    target: float,
    start: float,
    length: int = 2,
    min_frame: int | None = None,
    protected: set[int] | None = None,
) -> None:
    """Ease into `target` over the `length` frames ending at `frame`.

    The onset key carries the target value (the sync gate checks onsets); earlier
    keys interpolate from `start` upward, so the result is a ramp, not a dip.
    Ramp keys before `min_frame` or at a `protected` onset are skipped.
    """
    key_at(keys, frame, target)
    for i in range(1, length):
        f = frame - i
        if min_frame is not None and f < min_frame:
            continue
        if protected is not None and f in protected:
            continue
        key_at(keys, f, start + (target - start) * i / length)


def held(
    keys: dict[int, float], first_frame: int, last_frame: int, rest: float = 0.0
) -> list[list]:
    """Resolve sparse keys into a held (sample-and-hold) step curve.

    Keys are absolute values at their frame; unkeyed frames hold the previous
    key. Frames before the first key use `rest`; the last frame is emitted
    explicitly so consumers always see the end of the scene.
    """
    points: list[list] = []
    previous: float | None = None
    for frame in sorted(keys):
        value = keys[frame]
        if previous is None or value != previous:
            if previous is None and frame > first_frame:
                points.append([first_frame, rest])
            points.append([frame, value])
            previous = value
    if previous is None:
        return [[first_frame, rest], [last_frame, rest]]
    if points[-1][0] < last_frame:
        points.append([last_frame, previous])
    return points


def compress(
    keys: dict[int, float], first_frame: int, last_frame: int, default: float = 0.0
) -> list[list]:
    """Keep keys only where the value changes, plus first and last frame.

    Every frame in [first_frame, last_frame] must be present in `keys`; use
    `held()` for sparse step curves instead. Unkeyed frames use `default`.
    """
    points: list[list] = []
    previous: float | None = None
    for frame in range(first_frame, last_frame + 1):
        value = keys.get(frame, default)
        if previous is None or value != previous or frame in (first_frame, last_frame):
            points.append([frame, value])
            previous = value
    return points
