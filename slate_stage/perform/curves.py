"""Deterministic frame-quantised curve construction for performance.json.

No RNG: idle motion is a fixed sine over frame numbers; per-actor phase is derived
from a stable string hash so two runs are byte-identical.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from .channels import clamp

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


def ease(keys: dict[int, float], frame: int, start: float, target: float, length: int = 2) -> None:
    """Ease from `start` to `target` over `length` frames; onset key holds target."""
    key_at(keys, frame, target)
    for i in range(1, length):
        key_at(keys, frame - i, start + (target - start) * i / length)


def sample(
    func, first_frame: int, last_frame: int, actor: str, channel: str
) -> list[Key]:
    """Sample a continuous function at every frame, clamped to channel limits."""
    return [
        (f, clamp(channel, func(f), actor)) for f in range(first_frame, last_frame + 1)
    ]


def compress(
    keys: dict[int, float], first_frame: int, last_frame: int, default: float = 0.0
) -> list[list]:
    """Keys only where the value changes, plus first and last frame.

    Input keys cover every frame in [first_frame, last_frame]; output is a sorted
    [[frame, value], ...] list with no consecutive duplicate values. Unkeyed frames
    use `default` (e.g. 1.0 for Nine's scale channel).
    """
    points: list[list] = []
    previous: float | None = None
    for frame in range(first_frame, last_frame + 1):
        value = keys.get(frame, default)
        if previous is None or value != previous or frame in (first_frame, last_frame):
            points.append([frame, value])
            previous = value
    return points
