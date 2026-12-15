"""Lip-sync timing gate: cues.json v1 + performance.json v1 -> pass/fail.

CLI: python -m slate_stage.qa.sync <cues.json> <performance.json>
     [--json] [--tolerance-frames 1]
Exit 0 = pass, 1 = fail (one reason per line), 2 = bad input.

Checks:
  1. Every Rhubarb viseme of the lip-synced actor (a cast member with a
     ``jaw`` channel) carries the shape's target jaw value within
     +-tolerance frames of its quantised onset. The step curve's held value
     counts: it is what the director bakes. Rhubarb is the sync reference;
     words.json is not used.
  2. Speech channels (Nine jaw/optic; Ferrum grille/head_lift) stay at rest
     outside their actor's turns, with a 2-frame ease allowance. The check
     samples the *baked* curve at every frame across the full keyed span, so a
     held non-zero value before the first or after the last turn is caught.
     Idle channels exempt.
  3. Speaker glow (Nine optic, Ferrum grille) rises within ~80 ms (+1 frame)
     of each own turn's speech start and decays within ~250 ms (+1 frame)
     after speech end. The rise must be an actual transition from rest, not a
     glow that was already held high.
  4. Every turn has at least one non-X viseme (Nine) or non-zero grille value
     (Ferrum) inside its window, checked against the performance, so dropped
     turns are caught. A Nine turn whose only viseme is A (jaw target 0) is a
     legitimate closed-jaw beat and does not require jaw movement.

Inputs are schema-checked first: malformed JSON, wrong version, a missing
key, unsorted/duplicate key frames, unsupported actors or mismatched fps
exits 2 with an input-error reason instead of raising.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from slate_stage.perform.channels import NINE_JAW_SHAPES as JAW_SHAPES

from .gates import GateResult

# Actors with a jaw channel are the lip-synced ones; the cast with jaw drives
# viseme onsets. Kept as a named constant so the rule is documented, not magic.
MOUTH_ACTOR = "nine"
SPEECH_CHANNELS: dict[str, tuple[str, ...]] = {
    "nine": ("jaw", "optic"),
    "ferrum": ("grille", "head_lift"),
}
GLOW_CHANNEL: dict[str, str] = {"nine": "optic", "ferrum": "grille"}
EASE_FRAMES = 2
ATTACK_S = 0.08
RELEASE_S = 0.25
PLAIN_TOLERANCE = 1e-6

CUE_REQUIRED = {"fps", "lead_s", "turns", "visemes"}
TURN_REQUIRED = {
    "i", "actor", "start_s", "end_s", "speech_start_s", "speech_end_s"
}
VISEME_REQUIRED = {"actor", "shape", "t0"}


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


def sample_channel(points: list[list], lo: int, hi: int) -> list[float]:
    """Baked step-curve value for every frame in [lo, hi] (inclusive).

    Frames outside the curve's span are skipped. Sampling the held value rather
    than the explicit keys is what catches a value that stays non-zero with no
    key in the window.
    """
    out: list[float] = []
    for frame in range(lo, hi + 1):
        v = value_at(points, frame)
        if v is not None:
            out.append(v)
    return out


def frame_at(time_s: float, fps: int, lead: float) -> int:
    """Video frame for a scene-audio time (same rounding as the builder)."""
    return round((time_s + lead) * fps)


def _turn_label(turn: dict) -> str:
    return f"turn {turn['i']} ({turn['actor']} @ {turn['start_s']:.3f}s)"


def validate_inputs(cues: object, perf: object) -> str | None:
    """Return an input-error reason, or None when both documents are usable.

    Catches the structural problems (missing keys, wrong types) that would
    otherwise raise deep inside the checks and surface as a traceback instead
    of the documented exit 2.
    """
    if not isinstance(cues, dict):
        return "cues.json must be a JSON object"
    if not isinstance(perf, dict):
        return "performance.json must be a JSON object"
    if cues.get("version") != 1:
        return "cues.json must be version 1"
    if perf.get("version") != 1:
        return "performance.json must be version 1"
    for key in CUE_REQUIRED:
        if key not in cues:
            return f"cues.json missing {key!r}"
    fps, lead = cues["fps"], cues["lead_s"]
    if not isinstance(fps, int) or isinstance(fps, bool) or fps < 1:
        return "cues.json 'fps' must be a positive integer"
    if not isinstance(lead, (int, float)) or isinstance(lead, bool):
        return "cues.json 'lead_s' must be a number"
    if not isinstance(cues["turns"], list) or not isinstance(cues["visemes"], list):
        return "cues.json 'turns' and 'visemes' must be lists"
    if "actors" not in perf or not isinstance(perf["actors"], dict):
        return "performance.json missing 'actors' object"
    if "fps" not in perf:
        return "performance.json missing 'fps'"
    if perf["fps"] != fps:
        return (
            f"fps mismatch: cues fps={fps} performance fps={perf['fps']} "
            f"(frames are mapped with the cues fps)"
        )
    for turn in cues["turns"]:
        if not isinstance(turn, dict):
            return "cues.json turns must be objects"
        for key in TURN_REQUIRED:
            if key not in turn:
                return f"cues.json turn {turn.get('i')!r} missing {key!r}"
        for key in ("i",):
            if not isinstance(turn[key], int) or isinstance(turn[key], bool):
                return f"cues.json turn {key!r} must be an integer"
        if not isinstance(turn["actor"], str):
            return "cues.json turn 'actor' must be a string"
        for key in ("start_s", "end_s", "speech_start_s", "speech_end_s"):
            if not isinstance(turn[key], (int, float)) or isinstance(turn[key], bool):
                return f"cues.json turn {key!r} must be a number"
    for vis in cues["visemes"]:
        if not isinstance(vis, dict):
            return "cues.json visemes must be objects"
        for key in VISEME_REQUIRED:
            if key not in vis:
                return f"cues.json viseme missing {key!r}"
        if not isinstance(vis["actor"], str) or not isinstance(vis["shape"], str):
            return "cues.json viseme 'actor' and 'shape' must be strings"
        if not isinstance(vis["t0"], (int, float)) or isinstance(vis["t0"], bool):
            return "cues.json viseme 't0' must be a number"
    for actor, channels in perf["actors"].items():
        if not isinstance(channels, dict):
            return f"performance.json actor {actor!r} must be an object"
        for channel, points in channels.items():
            if not isinstance(points, list) or not all(
                isinstance(p, list) and len(p) == 2
                and isinstance(p[0], int) and not isinstance(p[0], bool)
                and isinstance(p[1], (int, float)) and not isinstance(p[1], bool)
                for p in points
            ):
                return (
                    f"performance.json {actor}.{channel} must be a list of "
                    f"[frame:int, value:number]"
                )
            frames = [p[0] for p in points]
            if frames != sorted(frames):
                return (
                    f"performance.json {actor}.{channel} frames must be sorted "
                    f"ascending (step curves are read by frame order)"
                )
            if len(set(frames)) != len(frames):
                return (
                    f"performance.json {actor}.{channel} has duplicate key frames"
                )
    supported = set(SPEECH_CHANNELS)
    for turn in cues["turns"]:
        if turn["actor"] not in supported:
            return (
                f"cues.json turn {turn['i']} has unsupported actor "
                f"{turn['actor']!r} (v1 supports {', '.join(sorted(supported))})"
            )
    for vis in cues["visemes"]:
        if vis["actor"] not in supported:
            return (
                f"cues.json viseme for unsupported actor {vis['actor']!r} "
                f"(v1 supports {', '.join(sorted(supported))})"
            )
    if not cues["turns"]:
        return "cues.json must contain at least one turn"
    return None


def check_onsets(cues: dict, perf: dict, tolerance: int) -> GateResult:
    """Every Rhubarb viseme onset lands within `tolerance` frames on the jaw curve."""
    res = GateResult()
    fps, lead = cues["fps"], cues["lead_s"]
    jaw = perf["actors"].get(MOUTH_ACTOR, {}).get("jaw", [])
    # Two Rhubarb visemes can quantise to the same frame. Ticket 3's builder
    # lets the later "real onset" win that frame, so the earlier shape's target
    # is not simultaneously representable. Group those onsets and accept any
    # colliding shape's target at the shared frame; still within the same
    # +-tolerance timing window (no tolerance loosened).
    onset_shapes: dict[int, set[str]] = {}
    for other in cues["visemes"]:
        if other["actor"] == MOUTH_ACTOR and other["shape"] in JAW_SHAPES:
            onset_shapes.setdefault(frame_at(other["t0"], fps, lead), set()).add(
                other["shape"]
            )
    for vis in cues["visemes"]:
        if vis["actor"] != MOUTH_ACTOR:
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
                    if t["actor"] == MOUTH_ACTOR
                    and t["start_s"] - 1e-6 <= vis["t0"] <= t["end_s"] + 1e-6
                ),
                None,
            )
            where = _turn_label(turn) if turn else f"{MOUTH_ACTOR} @ {vis['t0']:.3f}s"
            actual = value_at(jaw, onset)
            res.fail(
                f"viseme: {where} t={vis['t0']:.3f}s shape={shape} target={target} "
                f"not on jaw within {tolerance} frame(s) of frame {onset} "
                f"(value at onset={actual})"
            )
    return res


def _playback_span(points: list[list]) -> tuple[int, int]:
    """(first_key_frame, last_key_frame) of a nonempty, sorted curve."""
    return points[0][0], points[-1][0]


def check_speech_rest(cues: dict, perf: dict) -> GateResult:
    """Speech channels may not depart from rest outside their actor's turns.

    Samples the baked step curve frame by frame across the *full playback
    span* — every frame from the first to the last key of the curve, so an
    excursion held before the first turn or after the last turn is caught, not
    only the gaps between turns.
    """
    res = GateResult()
    fps, lead = cues["fps"], cues["lead_s"]
    for actor, channels in SPEECH_CHANNELS.items():
        own = [t for t in cues["turns"] if t["actor"] == actor]
        for channel in channels:
            points = perf["actors"].get(actor, {}).get(channel, [])
            if not points:
                # An actor with no turns is legitimately absent; only flag when
                # the performance actually carries the actor.
                if actor in perf["actors"]:
                    res.fail(f"rest: {actor}.{channel} channel missing from performance")
                continue
            span_lo, span_hi = _playback_span(points)
            # Union of turn windows widened by the ease allowance, as frames.
            allowed: list[tuple[int, int]] = [
                (
                    frame_at(t["start_s"], fps, lead) - EASE_FRAMES,
                    frame_at(t["end_s"], fps, lead) + EASE_FRAMES,
                )
                for t in own
            ]
            for frame in range(span_lo, span_hi + 1):
                value = value_at(points, frame)
                if value is None or abs(value) <= PLAIN_TOLERANCE:
                    continue
                if any(lo <= frame <= hi for lo, hi in allowed):
                    continue
                t = frame / fps - lead
                turn = next(
                    (
                        tr
                        for tr in own
                        if tr["start_s"] - EASE_FRAMES / fps
                        <= t
                        <= tr["end_s"] + EASE_FRAMES / fps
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
    """Speaker glow rises at speech start and decays within the release window.

    Samples the baked curve frame by frame (not just explicit keys), so a glow
    held high past speech end is caught even with no key in the window.
    """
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
        # A held-high glow is not evidence of a timely rise: require an
        # actual *transition* to a lit value inside the attack window, i.e. an
        # explicit key above rest whose preceding baked value is at rest.
        rise = [
            v
            for f, v in points
            if attack_lo <= f <= attack_hi
            and v > PLAIN_TOLERANCE
            and abs(value_at(points, f - 1) or 0.0) <= PLAIN_TOLERANCE
        ]
        if not rise:
            res.fail(
                f"glow: {_turn_label(turn)} {actor}.{channel} does not rise within "
                f"80ms (+1 frame) of speech start {turn['speech_start_s']:.3f}s"
            )
        release_hi = frame_at(turn["speech_end_s"] + RELEASE_S, fps, lead) + 1
        tail = sample_channel(points, end, release_hi)
        if tail and min(tail) > PLAIN_TOLERANCE:
            res.fail(
                f"glow: {_turn_label(turn)} {actor}.{channel} does not decay within "
                f"250ms (+1 frame) after speech end {turn['speech_end_s']:.3f}s"
            )
    return res


def check_turn_content(cues: dict, perf: dict) -> GateResult:
    """No dropped turns: each turn drives a viseme or non-zero grille value.

    The Nine check reads the performance jaw curve inside the turn window, so a
    dropped turn (no jaw movement in the map) is caught directly, not only via
    the onset check.
    """
    res = GateResult()
    fps, lead = cues["fps"], cues["lead_s"]
    for turn in cues["turns"]:
        actor = turn["actor"]
        start, end = turn["start_s"], turn["end_s"]
        if actor == MOUTH_ACTOR:
            content = [
                v
                for v in cues["visemes"]
                if v["actor"] == MOUTH_ACTOR
                and start - 1e-6 <= v["t0"] <= end + 1e-6
                and v["shape"] != "X"
            ]
            if not content:
                res.fail(
                    f"turn: {_turn_label(turn)} has no non-X viseme "
                    f"(possible dropped turn)"
                )
                continue
            # A is non-X but its jaw target is 0: a turn whose only viseme is A
            # is a legitimate closed-jaw beat. Require the performance jaw to
            # move only when the cues actually call for a non-zero target.
            wants_open = any(
                JAW_SHAPES.get(v["shape"], 0.0) > PLAIN_TOLERANCE for v in content
            )
            if wants_open:
                # Confirm the performance actually drives the jaw in this window.
                s_frame, e_frame = frame_at(start, fps, lead), frame_at(end, fps, lead)
                jaw = perf["actors"].get(MOUTH_ACTOR, {}).get("jaw", [])
                moved = [
                    v for v in sample_channel(jaw, s_frame, e_frame) if v > PLAIN_TOLERANCE
                ]
                if not moved:
                    res.fail(
                        f"turn: {_turn_label(turn)} has non-X visemes in cues but the "
                        f"performance jaw never leaves rest (possible dropped turn)"
                    )
        elif actor == "ferrum":
            points = perf["actors"].get("ferrum", {}).get("grille", [])
            s_frame, e_frame = frame_at(start, fps, lead), frame_at(end, fps, lead)
            active = [
                v for v in sample_channel(points, s_frame, e_frame) if v > PLAIN_TOLERANCE
            ]
            if not active:
                res.fail(
                    f"turn: {_turn_label(turn)} has no non-zero grille value "
                    f"(possible dropped turn)"
                )
    return res


def check_sync(cues: dict, perf: dict, tolerance: int = 1) -> GateResult:
    """Run every gate and merge results."""
    res = GateResult()
    res.merge(check_onsets(cues, perf, tolerance))
    res.merge(check_speech_rest(cues, perf))
    res.merge(check_glow(cues, perf))
    res.merge(check_turn_content(cues, perf))
    return res


def max_offset_frames(cues: dict, perf: dict, max_search: int = 10) -> int:
    """Largest distance (frames) from any Nine viseme onset to its jaw target.

    For each Nine viseme the smallest ``d`` in ``0..max_search`` is found where
    the baked jaw curve holds one of the onset's target values at ``onset + d``
    or ``max(0, onset - d)`` (same collision grouping and ``PLAIN_TOLERANCE`` as
    ``check_onsets``). A viseme with no match counts as ``max_search + 1``.
    Returns the maximum, or 0 when there are no Nine visemes.
    """
    fps, lead = cues["fps"], cues["lead_s"]
    jaw = perf["actors"].get(MOUTH_ACTOR, {}).get("jaw", [])
    onset_shapes: dict[int, set[str]] = {}
    for other in cues["visemes"]:
        if other["actor"] == MOUTH_ACTOR and other["shape"] in JAW_SHAPES:
            onset_shapes.setdefault(frame_at(other["t0"], fps, lead), set()).add(
                other["shape"]
            )

    def hits(frame: int, targets: set[float]) -> bool:
        held = value_at(jaw, frame)
        if held is not None and any(abs(held - t) <= PLAIN_TOLERANCE for t in targets):
            return True
        return any(
            kf == frame and any(abs(kv - t) <= PLAIN_TOLERANCE for t in targets)
            for kf, kv in jaw
        )

    worst = 0
    for vis in cues["visemes"]:
        if vis["actor"] != MOUTH_ACTOR or vis["shape"] not in JAW_SHAPES:
            continue
        onset = frame_at(vis["t0"], fps, lead)
        targets = {
            JAW_SHAPES[s] for s in onset_shapes.get(onset, {vis["shape"]})
        }
        found = max_search + 1
        for d in range(0, max_search + 1):
            if hits(onset + d, targets) or hits(max(0, onset - d), targets):
                found = d
                break
        worst = max(worst, found)
    return worst


def analyze(cues_path: Path, perf_path: Path, tolerance: int = 1) -> dict:
    """Load both documents and return ``{passed, reasons, max_offset_frames}``.

    Raises ``ValueError`` (the input-error reason) for unusable documents.
    """
    cues = json.loads(Path(cues_path).read_text(encoding="utf-8"))
    perf = json.loads(Path(perf_path).read_text(encoding="utf-8"))
    err = validate_inputs(cues, perf)
    if err is not None:
        raise ValueError(err)
    res = check_sync(cues, perf, tolerance)
    return {
        "passed": res.passed,
        "reasons": res.reasons,
        "max_offset_frames": max_offset_frames(cues, perf),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lip-sync timing gate")
    parser.add_argument("cues", type=Path, help="cues.json v1")
    parser.add_argument("performance", type=Path, help="performance.json v1")
    parser.add_argument("--json", action="store_true", help="emit JSON result")
    parser.add_argument(
        "--tolerance-frames",
        type=int,
        default=1,
        help="onset tolerance in frames (default 1)",
    )
    args = parser.parse_args(argv)
    if args.tolerance_frames < 0:
        parser.error("--tolerance-frames must be >= 0")

    try:
        cues = json.loads(args.cues.read_text(encoding="utf-8"))
        perf = json.loads(args.performance.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2

    problem = validate_inputs(cues, perf)
    if problem is not None:
        print(f"input error: {problem}", file=sys.stderr)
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
