"""Lip-sync timing gate: cues.json v1 + performance.json v1 -> pass/fail.

CLI: python -m slate_stage.qa.sync <cues.json> <performance.json>
     [--json] [--tolerance-frames 1]
Exit 0 = pass, 1 = fail (one reason per line), 2 = bad input.

Checks:
  1. Every Rhubarb viseme of a mouth actor (a cast member with a ``jaw`` channel)
     carries the shape's target jaw value within +-tolerance frames of its
     quantised onset. The step curve's held value counts: it is what the
     director bakes. Rhubarb is the sync reference; words.json is not used.
  2. Speech channels (Nine jaw; Ferrum grille/head_lift) stay at rest outside
     their actor's turns, with a 2-frame ease allowance. Idle channels exempt.
  3. Speaker glow (Nine optic, Ferrum grille) rises within ~80 ms (+1 frame)
     of each own turn's speech start and decays within ~250 ms (+1 frame)
     after speech end.
  4. Every turn has at least one non-X viseme (Nine) or non-zero grille value
     (Ferrum) inside its window, so dropped turns are caught.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .gates import GateResult

# Shape -> jaw target, mirrored from slate_stage.perform.channels so the gate
# stays pure and can validate a performance.json without importing the builder.
JAW_SHAPES: dict[str, float] = {
    "X": 0.0,
    "A": 0.0,
    "B": 0.25,
    "C": 0.5,
    "D": 1.0,
    "E": 0.6,
    "F": 0.3,
    "G": 0.2,
    "H": 0.45,
}
SPEECH_CHANNELS: dict[str, tuple[str, ...]] = {
    "nine": ("jaw", "optic"),
    "ferrum": ("grille", "head_lift"),
}
GLOW_CHANNEL: dict[str, str] = {"nine": "optic", "ferrum": "grille"}
EASE_FRAMES = 2
ATTACK_S = 0.08
RELEASE_S = 0.25
PLAIN_TOLERANCE = 1e-6


def value_at(points: list[list], frame: int) -> float | None:
    """Held step-curve value at `frame`, or None outside the curve's span."""
    if not points:
        return None
    if frame < points[0][0]:
        return None
    value = float(points[0][1])
    for f, v in points:
        if f <= frame:
            value = float(v)
        else:
            break
    return value


def frame_at(time_s: float, fps: int, lead: float) -> int:
    """Video frame for a scene-audio time (same rounding as the builder)."""
    return round((time_s + lead) * fps)


def _turn_label(turn: dict) -> str:
    return f"turn {turn['i']} ({turn['actor']} @ {turn['start_s']:.3f}s)"


def check_onsets(
    cues: dict, perf: dict, tolerance: int
) -> GateResult:
    """Every Rhubarb viseme onset lands within `tolerance` frames on the jaw curve."""
    res = GateResult()
    fps, lead = cues["fps"], cues["lead_s"]
    jaw = perf["actors"].get("nine", {}).get("jaw", [])
    # Two Rhubarb visemes can quantise to the same frame. Ticket 3's builder
    # lets the later "real onset" win that frame, so the earlier shape's target
    # is not simultaneously representable. Group those onsets and accept any
    # colliding shape's target at the shared frame; still within the same
    # +-tolerance timing window (no tolerance loosened).
    onset_shapes: dict[int, set[str]] = {}
    for other in cues["visemes"]:
        if other["actor"] == "nine" and other["shape"] in JAW_SHAPES:
            onset_shapes.setdefault(frame_at(other["t0"], fps, lead), set()).add(
                other["shape"]
            )
    for vis in cues["visemes"]:
        if vis["actor"] != "nine":
            continue  # only cast members with a jaw channel are lip-synced
        shape = vis["shape"]
        target = JAW_SHAPES.get(shape)
        if target is None:
            res.fail(f"viseme: unknown shape {shape!r} at {vis['t0']:.3f}s")
            continue
        onset = frame_at(vis["t0"], fps, lead)
        targets = {JAW_SHAPES[s] for s in onset_shapes.get(onset, {shape})}
        ok = False
        for f in range(onset - tolerance, onset + tolerance + 1):
            if f < 0:
                continue
            # An explicit key with the target within the window is a direct hit.
            if any(kf == f and any(abs(kv - t) <= PLAIN_TOLERANCE for t in targets)
                   for kf, kv in jaw):
                ok = True
                break
            # Or the baked step curve already carries the target at that frame.
            # (Silent X/A onsets frequently hold 0 with no explicit key.)
            held = value_at(jaw, f)
            if held is not None and any(abs(held - t) <= PLAIN_TOLERANCE for t in targets):
                ok = True
                break
        if not ok:
            turn = next(
                (
                    t
                    for t in cues["turns"]
                    if t["actor"] == "nine"
                    and t["start_s"] - 1e-6 <= vis["t0"] <= t["end_s"] + 1e-6
                ),
                None,
            )
            where = _turn_label(turn) if turn else f"nine @ {vis['t0']:.3f}s"
            actual = value_at(jaw, onset)
            res.fail(
                f"viseme: {where} t={vis['t0']:.3f}s shape={shape} target={target} "
                f"not on jaw within {tolerance} frame(s) of frame {onset} "
                f"(value at onset={actual})"
            )
    return res


def check_speech_rest(cues: dict, perf: dict) -> GateResult:
    """Speech channels may not depart from rest outside their actor's turns."""
    res = GateResult()
    fps, lead = cues["fps"], cues["lead_s"]
    for actor, channels in SPEECH_CHANNELS.items():
        own = [t for t in cues["turns"] if t["actor"] == actor]
        if not own:
            continue
        for channel in channels:
            points = perf["actors"].get(actor, {}).get(channel, [])
            if not points:
                res.fail(f"rest: {actor}.{channel} channel missing from performance")
                continue
            for frame, value in points:
                t = frame / fps - lead
                inside = any(
                    turn["start_s"] - EASE_FRAMES / fps <= t <= turn["end_s"] + EASE_FRAMES / fps
                    for turn in own
                )
                if inside or abs(value) <= PLAIN_TOLERANCE:
                    continue
                turn = next(
                    (
                        tr
                        for tr in own
                        if tr["start_s"] <= t <= tr["end_s"]
                    ),
                    None,
                )
                where = _turn_label(turn) if turn else f"outside own turns @ {t:.3f}s"
                res.fail(
                    f"rest: {actor}.{channel}={value} at frame {frame} (t={t:.3f}s) "
                    f"departs from rest; {where}"
                )
    return res


def check_glow(cues: dict, perf: dict) -> GateResult:
    """Speaker glow rises at speech start and decays within the release window."""
    res = GateResult()
    fps, lead = cues["fps"], cues["lead_s"]
    for turn in cues["turns"]:
        actor = turn["actor"]
        channel = GLOW_CHANNEL.get(actor)
        if channel is None:
            continue
        points = perf["actors"].get(actor, {}).get(channel, [])
        if not points:
            res.fail(f"glow: {_turn_label(turn)} {actor}.{channel} channel missing")
            continue
        start = frame_at(turn["speech_start_s"], fps, lead)
        end = frame_at(turn["speech_end_s"], fps, lead)
        attack_lo = frame_at(turn["speech_start_s"] - ATTACK_S, fps, lead) - 1
        attack_hi = start + 1
        rise = [
            v
            for f, v in points
            if attack_lo <= f <= attack_hi and v > PLAIN_TOLERANCE
        ]
        if not rise:
            res.fail(
                f"glow: {_turn_label(turn)} {actor}.{channel} does not rise within "
                f"80ms (+1 frame) of speech start {turn['speech_start_s']:.3f}s"
            )
        release_hi = frame_at(turn["speech_end_s"] + RELEASE_S, fps, lead) + 1
        tail = [v for f, v in points if end <= f <= release_hi]
        if tail and min(tail) > PLAIN_TOLERANCE:
            res.fail(
                f"glow: {_turn_label(turn)} {actor}.{channel} does not decay within "
                f"250ms (+1 frame) after speech end {turn['speech_end_s']:.3f}s"
            )
    return res


def check_turn_content(cues: dict, perf: dict) -> GateResult:
    """No dropped turns: each turn drives a viseme or non-zero grille value."""
    res = GateResult()
    fps, lead = cues["fps"], cues["lead_s"]
    for turn in cues["turns"]:
        actor = turn["actor"]
        start, end = turn["start_s"], turn["end_s"]
        if actor == "nine":
            content = [
                v
                for v in cues["visemes"]
                if v["actor"] == "nine"
                and start - 1e-6 <= v["t0"] <= end + 1e-6
                and v["shape"] != "X"
            ]
            if not content:
                res.fail(
                    f"turn: {_turn_label(turn)} has no non-X viseme "
                    f"(possible dropped turn)"
                )
        elif actor == "ferrum":
            points = perf["actors"].get("ferrum", {}).get("grille", [])
            s_frame, e_frame = frame_at(start, fps, lead), frame_at(end, fps, lead)
            active = [
                v
                for f, v in points
                if s_frame <= f <= e_frame and v > PLAIN_TOLERANCE
            ]
            if not active:
                res.fail(
                    f"turn: {_turn_label(turn)} has no non-zero grille value "
                    f"(possible dropped turn)"
                )
    return res


def check_sync(
    cues: dict, perf: dict, tolerance: int = 1
) -> GateResult:
    """Run every gate and merge results."""
    res = GateResult()
    res.merge(check_onsets(cues, perf, tolerance))
    res.merge(check_speech_rest(cues, perf))
    res.merge(check_glow(cues, perf))
    res.merge(check_turn_content(cues, perf))
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lip-sync timing gate")
    parser.add_argument("cues", type=Path, help="cues.json v1")
    parser.add_argument("performance", type=Path, help="performance.json v1")
    parser.add_argument("--json", action="store_true", help="emit JSON result")
    parser.add_argument(
        "--tolerance-frames", type=int, default=1, help="onset tolerance in frames (default 1)"
    )
    args = parser.parse_args(argv)
    if args.tolerance_frames < 0:
        parser.error("--tolerance-frames must be >= 0")

    try:
        cues = json.loads(args.cues.read_text(encoding="utf-8"))
        perf = json.loads(args.performance.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    if cues.get("version") != 1 or perf.get("version") != 1:
        print("input error: cues.json and performance.json must be version 1", file=sys.stderr)
        return 2

    result = check_sync(cues, perf, args.tolerance_frames)
    if args.json:
        print(json.dumps({"passed": result.passed, "reasons": result.reasons}))
    else:
        print("PASS" if result.passed else "FAIL")
        for reason in result.reasons:
            print(f"  - {reason}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
