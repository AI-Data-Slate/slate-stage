"""Acting map: cues.json -> per-actor channel curves.

Nine (DRONE) gets jaw, optic, hover, tilt, push.
Ferrum (ADEPT) gets grille, head_lift, staff_tip, staff_lift, monocle, servo, head_tilt.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from .channels import (
    ACCENT_RELEASE_FRAMES,
    CHANNEL_SPECS,
    FERRUM_SWAY_PERIOD_S,
    FERRUM_SWAY_SERVO_A_DEG,
    FERRUM_SWAY_SERVO_B_DEG,
    GRILLE_ATTACK_S,
    GRILLE_RELEASE_S,
    JAW_EASE_FRAMES,
    NINE_HOVER_AMPLITUDE,
    NINE_HOVER_PERIOD_S,
    NINE_JAW_SHAPES,
    NINE_PUSH_SCALE,
    NINE_TILT_DEG,
    OPTIC_ATTACK_S,
    OPTIC_RELEASE_S,
    STAFF_LIFT_MAX,
    STAFF_TIP_MAX_DEG,
    clamp,
    mood_for,
)
from .curves import compress, ease_to, frame_at, held, phase

IDLE_SWAY = {
    "servo_a": FERRUM_SWAY_SERVO_A_DEG,
    "servo_b": FERRUM_SWAY_SERVO_B_DEG,
}
REST_SPECS = {"jaw": "nine", "optic": "nine", "grille": "ferrum", "head_lift": "ferrum"}


class ActorRules:
    """Shared turn-boundary helpers for both actors."""

    fps: int
    lead: float
    turns: list[dict]
    first_frame: int
    last_frame: int
    scene_first: int
    scene_last: int

    def turn_starts(self) -> set[int]:
        return {frame_at(t["start_s"], self.fps, self.lead) for t in self.turns}

    def turn_ends(self) -> set[int]:
        return {frame_at(t["end_s"], self.fps, self.lead) for t in self.turns}

    def rest_frames(self) -> set[int]:
        return self.turn_starts() | self.turn_ends() | {self.first_frame, self.last_frame}


def scene_span(cues: dict) -> tuple[int, int]:
    """Frame span of the whole scene: frame 0 to the last turn end or cue duration.

    Idle channels (hover, blinks, sway) run across this span for every actor so a
    visible host never freezes before its first turn or after its last one.
    """
    fps, lead = cues["fps"], cues["lead_s"]
    ends = [frame_at(t["end_s"], fps, lead) for t in cues["turns"]]
    starts = [frame_at(t["start_s"], fps, lead) for t in cues["turns"]]
    duration = cues.get("duration")
    if (
        isinstance(duration, int | float)
        and not isinstance(duration, bool)
        and math.isfinite(duration)
        and duration > 0
    ):
        ends.append(frame_at(duration, fps, lead))
    first = max(0, min([0, *starts]))
    last = max([first, *ends])
    return first, last


def envelope_at(env: list[float], rate: int, t: float) -> float:
    """Sample a rounded 100 Hz envelope at time t (scene seconds)."""
    if not env:
        return 0.0
    i = int(t * rate)
    if i < 0 or i >= len(env):
        return 0.0
    return float(env[i])


def envelope_curve(
    cues: dict, actor: str, channel: str, attack: float, release: float
) -> dict[int, float]:
    """Frame-keyed envelope with attack/release applied to the sampled RMS.

    A short RMS pulse inside a long turn stays short: attack/release smooth its
    edges but do not stretch it to the whole turn. Values are zero outside the
    actor's own speech windows.
    """
    fps, lead = cues["fps"], cues["lead_s"]
    env = cues["envelope"].get(actor, [])
    rate = cues["envelope"]["rate"]
    windows = [
        (t["speech_start_s"], t["speech_end_s"]) for t in cues["turns"] if t["actor"] == actor
    ]
    keys: dict[int, float] = {}
    if not windows:
        return keys
    first = frame_at(min(w[0] for w in windows), fps, lead)
    last = frame_at(max(w[1] for w in windows), fps, lead)
    for f in range(first, last + 1):
        t = f / fps - lead  # scene-audio time for this video frame
        value = 0.0
        for start, end in windows:
            if t < start or t > end:
                continue
            raw = envelope_at(env, rate, t)
            a = min(raw, raw * (t - start) / attack) if attack > 0 else raw
            r = min(raw, raw * (end - t) / release) if release > 0 else raw
            value = max(value, min(a, r))
        keys[f] = clamp(channel, value, actor)
    return keys


def add_rest(
    keys: dict[int, float], first_frame: int, last_frame: int, actor: str, channel: str
) -> None:
    """Force rest keys at first and last frame for speech channels."""
    rest = clamp(channel, 0.0, actor)
    keys.setdefault(first_frame, rest)
    keys[last_frame] = rest


def accent_curve(
    frames: Iterable[int],
    actor: str,
    channel: str,
    amplitude: float,
    first_frame: int,
    last_frame: int,
) -> list[list]:
    """Word onsets as accents that decay to rest, so each word can retrigger."""
    keys: dict[int, float] = {}
    for f in frames:
        peak = clamp(channel, amplitude, actor)
        keys[f] = peak
        for offset in range(1, ACCENT_RELEASE_FRAMES + 2):
            decay_frame = f + offset
            decay = clamp(
                channel,
                peak * (1 - offset / (ACCENT_RELEASE_FRAMES + 1)),
                actor,
            )
            keys[decay_frame] = max(keys.get(decay_frame, 0.0), decay)
    return held(keys, first_frame, last_frame)


class NineActor(ActorRules):
    actor = "nine"

    def __init__(self, cues: dict):
        self.cues = cues
        self.fps = cues["fps"]
        self.lead = cues["lead_s"]
        self.turns = [t for t in cues["turns"] if t["actor"] == self.actor]
        self.turn_ids = {t["i"] for t in self.turns}
        self.visemes = sorted(
            [v for v in cues["visemes"] if v["actor"] == self.actor], key=lambda v: v["t0"]
        )
        self.words = sorted(
            [w for w in cues["words"] if w["turn"] in self.turn_ids], key=lambda w: w["t0"]
        )
        self.first_frame = frame_at(self.turns[0]["start_s"], self.fps, self.lead)
        self.last_frame = frame_at(max(t["end_s"] for t in self.turns), self.fps, self.lead)
        self.scene_first, self.scene_last = scene_span(cues)
        self._ph = phase(self.actor)

    def jaw(self) -> list[list]:
        """Jaw open 0..1 from Rhubarb shapes, 2-frame forward ease, held to next cue."""
        keys: dict[int, float] = {}
        onsets: set[int] = set()
        for turn in self.turns:
            start = frame_at(turn["start_s"], self.fps, self.lead)
            end = frame_at(turn["end_s"], self.fps, self.lead)
            keys.setdefault(start, 0.0)
            keys.setdefault(end, 0.0)
            previous = 0.0  # each turn starts from rest
            for vis in self.visemes:
                if not (turn["start_s"] - 1e-6 <= vis["t0"] <= turn["end_s"] + 1e-6):
                    continue
                onset = frame_at(vis["t0"], self.fps, self.lead)
                target = NINE_JAW_SHAPES[vis["shape"]]
                # Onsets are protected: ramps and rest keys never overwrite them.
                if onset in onsets:
                    keys[onset] = target
                    previous = target
                    continue
                ease_to(
                    keys,
                    onset,
                    target,
                    previous,
                    JAW_EASE_FRAMES,
                    min_frame=start,
                    protected=onsets,
                )
                onsets.add(onset)
                previous = target
        return held(keys, self.first_frame, self.last_frame)

    def optic(self) -> list[list]:
        keys = envelope_curve(self.cues, self.actor, "optic", OPTIC_ATTACK_S, OPTIC_RELEASE_S)
        add_rest(keys, self.first_frame, self.last_frame, self.actor, "optic")
        return compress(keys, self.first_frame, self.last_frame)

    def hover(self) -> list[list]:
        keys: dict[int, float] = {}
        for f in range(self.scene_first, self.scene_last + 1):
            t = f / self.fps
            keys[f] = clamp(
                "hover",
                NINE_HOVER_AMPLITUDE * math.sin(2 * math.pi * t / NINE_HOVER_PERIOD_S + self._ph),
                self.actor,
            )
        return compress(keys, self.scene_first, self.scene_last)

    def tilt(self) -> list[list]:
        frames = [frame_at(word["t0"], self.fps, self.lead) for word in self.words]
        return accent_curve(
            frames, self.actor, "tilt", NINE_TILT_DEG, self.first_frame, self.last_frame
        )

    def push(self) -> list[list]:
        keys: dict[int, float] = {self.first_frame: 1.0, self.last_frame: 1.0}
        for turn in self.turns:
            keys[frame_at(turn["start_s"], self.fps, self.lead)] = NINE_PUSH_SCALE
            keys[frame_at(turn["end_s"], self.fps, self.lead)] = 1.0
        return held(keys, self.first_frame, self.last_frame, rest=1.0)

    def build(self) -> dict[str, list[list]]:
        return {
            "jaw": self.jaw(),
            "optic": self.optic(),
            "hover": self.hover(),
            "tilt": self.tilt(),
            "push": self.push(),
        }


class FerrumActor(ActorRules):
    actor = "ferrum"

    def __init__(self, cues: dict, scene_emotions: dict[int, str] | None = None):
        self.cues = cues
        self.fps = cues["fps"]
        self.lead = cues["lead_s"]
        self.turns = [t for t in cues["turns"] if t["actor"] == self.actor]
        self.turn_ids = {t["i"] for t in self.turns}
        self.words = sorted(
            [w for w in cues["words"] if w["turn"] in self.turn_ids], key=lambda w: w["t0"]
        )
        self.first_frame = frame_at(self.turns[0]["start_s"], self.fps, self.lead)
        self.last_frame = frame_at(max(t["end_s"] for t in self.turns), self.fps, self.lead)
        self.scene_first, self.scene_last = scene_span(cues)
        self._ph = phase(self.actor)
        self.emotions = scene_emotions or {}

    def grille(self) -> list[list]:
        keys = envelope_curve(self.cues, self.actor, "grille", GRILLE_ATTACK_S, GRILLE_RELEASE_S)
        add_rest(keys, self.first_frame, self.last_frame, self.actor, "grille")
        return compress(keys, self.first_frame, self.last_frame)

    def head_lift(self) -> list[list]:
        frames: list[int] = []
        for word in self.words:
            if any(
                word["t0"] < turn["start_s"] - 1e-6
                for turn in self.turns
                if word["turn"] == turn["i"]
            ):
                continue  # a cue before the actor's turn is not their speech
            frames.append(frame_at(word["t0"], self.fps, self.lead))
        return accent_curve(frames, self.actor, "head_lift", 0.3, self.first_frame, self.last_frame)

    def staff_tip(self) -> list[list]:
        keys: dict[int, float] = {}
        for turn in self.turns:
            base = STAFF_TIP_MAX_DEG * 0.6
            offset = mood_for(self.emotions.get(turn["i"])).get("staff_tip", 0.0)
            keys[frame_at(turn["start_s"], self.fps, self.lead)] = clamp(
                "staff_tip", base + offset, self.actor
            )
            keys[frame_at(turn["end_s"], self.fps, self.lead)] = 0.0
        return held(keys, self.first_frame, self.last_frame)

    def staff_lift(self) -> list[list]:
        keys: dict[int, float] = {}
        for turn in self.turns:
            base = STAFF_LIFT_MAX * 0.5
            offset = mood_for(self.emotions.get(turn["i"])).get("staff_lift", 0.0)
            keys[frame_at(turn["start_s"], self.fps, self.lead)] = clamp(
                "staff_lift", base + offset, self.actor
            )
            keys[frame_at(turn["end_s"], self.fps, self.lead)] = 0.0
        return held(keys, self.first_frame, self.last_frame)

    def _mood_value(self, channel: str, turn: dict | None, frame: int, blink: float) -> float:
        """Channel value at `frame` from the mood active for `turn`."""
        rest = CHANNEL_SPECS[self.actor][channel]["rest"]
        value = rest
        if turn is not None:
            emotion = self.emotions.get(turn["i"], "neutral")
            value = rest + mood_for(emotion).get(channel, 0.0)
        elif blink and frame / self.fps >= 4.0 and frame / self.fps % 4.0 < 0.1:
            # Idle blink: Ferrum blinks while listening, independent of mood.
            # The first blink period is skipped so frame 0..N start at rest.
            value += blink
        if channel in IDLE_SWAY:
            # Continuous sway, also under a turn's mood, so there is no snap at turn edges.
            amplitude = IDLE_SWAY[channel]
            t = frame / self.fps
            value += amplitude * math.sin(2 * math.pi * t / FERRUM_SWAY_PERIOD_S + self._ph)
        return clamp(channel, value, self.actor)

    def _mood_channel(self, channel: str, blink: float = 0.0) -> list[list]:
        keys: dict[int, float] = {}
        # Mood applies to the whole turn window, not just its start frame.
        for f in range(self.scene_first, self.scene_last + 1):
            turn = next(
                (
                    t
                    for t in self.turns
                    if frame_at(t["start_s"], self.fps, self.lead)
                    <= f
                    <= frame_at(t["end_s"], self.fps, self.lead)
                ),
                None,
            )
            keys[f] = self._mood_value(channel, turn, f, blink)
        return compress(keys, self.scene_first, self.scene_last)

    def monocle_iris(self) -> list[list]:
        return self._mood_channel("monocle_iris", blink=-0.5)

    def monocle_lid(self) -> list[list]:
        return self._mood_channel("monocle_lid", blink=0.5)

    def servo_a(self) -> list[list]:
        return self._mood_channel("servo_a")

    def servo_b(self) -> list[list]:
        return self._mood_channel("servo_b")

    def head_tilt(self) -> list[list]:
        return self._mood_channel("head_tilt")

    def build(self) -> dict[str, list[list]]:
        return {
            "grille": self.grille(),
            "head_lift": self.head_lift(),
            "staff_tip": self.staff_tip(),
            "staff_lift": self.staff_lift(),
            "monocle_iris": self.monocle_iris(),
            "monocle_lid": self.monocle_lid(),
            "servo_a": self.servo_a(),
            "servo_b": self.servo_b(),
            "head_tilt": self.head_tilt(),
        }


def scene_emotions_from_scene(scene: dict) -> dict[str, str]:
    """Map beat start time -> mood for Ferrum beats with a known emotion.

    Keys are scene-time seconds as floats. Beat indices are not turn indices
    (scene files are sparse), so callers match by start time with tolerance.
    """
    result: dict[str, str] = {}
    for beat in scene.get("beats", []):
        if beat.get("actor_id") != "ferrum":
            continue
        actions = beat.get("actions") or {}
        emotion = (actions.get("emotion") or "").strip().lower()
        # A YAML integer t_start is a time in seconds, never a turn index.
        result[str(float(beat.get("t_start", 0.0)))] = emotion
    return result


def build_performance(cues: dict, emotions: dict | None = None) -> dict:
    """Build performance.json v1 from cues + optional emotion windows.

    `emotions` maps a turn index (int) or a scene start time (float/str) to a
    mood name. Times are matched to the nearest Ferrum turn start within
    0.1 s so a beat a few frames off still selects its mood.
    """
    actors: dict[str, dict] = {}
    fps = cues["fps"]

    if any(t["actor"] == "nine" for t in cues["turns"]):
        nine = NineActor(cues)
        if nine.first_frame <= nine.last_frame:
            actors["nine"] = nine.build()

    if any(t["actor"] == "ferrum" for t in cues["turns"]):
        # Normalise time-keyed emotions to turn indices.
        turn_emotions: dict[int, str] = {}
        ferrum_turns = [t for t in cues["turns"] if t["actor"] == "ferrum"]
        for key, value in (emotions or {}).items():
            if (
                isinstance(key, int)
                and not isinstance(key, bool)
                and 0 <= key < len(cues["turns"])
                and any(t["i"] == key for t in ferrum_turns)
            ):
                # An explicit int that names a Ferrum turn is an index; other
                # integers (including YAML beat times) are treated as seconds.
                turn_emotions[key] = value
                continue
            try:
                t_key = float(key)
            except (TypeError, ValueError):
                continue
            best = min(
                ferrum_turns,
                key=lambda t: abs(t["start_s"] - t_key),
                default=None,
            )
            if best is not None and abs(best["start_s"] - t_key) <= 0.1:
                turn_emotions[best["i"]] = str(value).strip().lower()
        ferrum = FerrumActor(cues, turn_emotions)
        if ferrum.first_frame <= ferrum.last_frame:
            actors["ferrum"] = ferrum.build()

    return {"version": 1, "fps": fps, "actors": actors}
