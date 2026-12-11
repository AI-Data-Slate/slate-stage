"""Acting map: cues.json -> per-actor channel curves.

Nine (DRONE) gets jaw, optic, hover, tilt, push.
Ferrum (ADEPT) gets grille, head_lift, staff_tip, staff_lift, monocle, servo, head_tilt.
"""

from __future__ import annotations

import math

from .channels import (
    GRILLE_ATTACK_S,
    GRILLE_RELEASE_S,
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
from .curves import compress, frame_at, phase

REST_SPECS = {"jaw": "nine", "optic": "nine", "grille": "ferrum", "head_lift": "ferrum"}


def envelope_at(env: list[float], rate: int, t: float) -> float:
    """Sample a rounded 100 Hz envelope at time t (scene seconds)."""
    if not env:
        return 0.0
    i = int(t * rate)
    if i < 0 or i >= len(env):
        return 0.0
    return float(env[i])


def envelope_spans(
    cues: dict, actor: str, attack: float, release: float
) -> list[tuple[float, float, float]]:
    """Build (start, end, peak) spans from turns and the inline envelope."""
    env = cues["envelope"].get(actor, [])
    rate = cues["envelope"]["rate"]
    spans = []
    for turn in cues["turns"]:
        if turn["actor"] != actor:
            continue
        start, end = turn["speech_start_s"], turn["speech_end_s"]
        count = int((end - start) * rate) + 1
        peak = max((envelope_at(env, rate, start + i / rate) for i in range(count)), default=0.0)
        spans.append((start, end, peak))
    return spans


def envelope_curve(
    cues: dict, actor: str, channel: str, attack: float, release: float
) -> dict[int, float]:
    """Frame-keyed envelope curve with attack/release, zero outside own turns."""
    fps, lead = cues["fps"], cues["lead_s"]
    spans = envelope_spans(cues, actor, attack, release)
    keys: dict[int, float] = {}
    if not spans:
        return keys
    first = frame_at(spans[0][0], fps, lead)
    last = frame_at(max(s[1] for s in spans), fps, lead)
    for f in range(first, last + 1):
        t = f / fps - lead  # scene-audio time for this video frame
        value = 0.0
        for start, end, peak in spans:
            if t < start or t > end:
                continue
            a = min(peak, peak * (t - start) / attack) if attack > 0 else peak
            r = min(peak, peak * (end - t) / release) if release > 0 else peak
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


class NineActor:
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
        self._ph = phase(self.actor)

    def jaw(self) -> list[list]:
        """Jaw open 0..1 from Rhubarb shapes, 2-frame forward ease."""
        keys: dict[int, float] = {}
        previous = 0.0
        for vis in self.visemes:
            onset = frame_at(vis["t0"], self.fps, self.lead)
            target = NINE_JAW_SHAPES[vis["shape"]]
            # The key at the onset frame carries the shape's target value.
            keys[onset] = target
            for offset in range(1, 3):
                keys[onset + offset] = previous + (target - previous) * offset / 2
            previous = target
        for turn in self.turns:
            keys[frame_at(turn["end_s"], self.fps, self.lead)] = 0.0
        add_rest(keys, self.first_frame, self.last_frame, self.actor, "jaw")
        return compress(keys, self.first_frame, self.last_frame)

    def optic(self) -> list[list]:
        keys = envelope_curve(
            self.cues, self.actor, "optic", OPTIC_ATTACK_S, OPTIC_RELEASE_S
        )
        add_rest(keys, self.first_frame, self.last_frame, self.actor, "optic")
        return compress(keys, self.first_frame, self.last_frame)

    def hover(self) -> list[list]:
        keys: dict[int, float] = {}
        for f in range(self.first_frame, self.last_frame + 1):
            t = f / self.fps
            keys[f] = clamp(
                "hover",
                math.sin(2 * math.pi * t / NINE_HOVER_PERIOD_S + self._ph),
                self.actor,
            )
        return compress(keys, self.first_frame, self.last_frame)

    def tilt(self) -> list[list]:
        keys: dict[int, float] = {}
        for word in self.words:
            keys[frame_at(word["t0"], self.fps, self.lead)] = clamp(
                "tilt", NINE_TILT_DEG, self.actor
            )
        return compress(keys, self.first_frame, self.last_frame)

    def push(self) -> list[list]:
        keys: dict[int, float] = {}
        for turn in self.turns:
            keys[frame_at(turn["start_s"], self.fps, self.lead)] = 1.0
            keys[frame_at(turn["end_s"], self.fps, self.lead)] = NINE_PUSH_SCALE
        return compress(keys, self.first_frame, self.last_frame, default=1.0)

    def build(self) -> dict[str, list[list]]:
        return {
            "jaw": self.jaw(),
            "optic": self.optic(),
            "hover": self.hover(),
            "tilt": self.tilt(),
            "push": self.push(),
        }


class FerrumActor:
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
        self._ph = phase(self.actor)
        self.emotions = scene_emotions or {}

    def grille(self) -> list[list]:
        keys = envelope_curve(
            self.cues, self.actor, "grille", GRILLE_ATTACK_S, GRILLE_RELEASE_S
        )
        add_rest(keys, self.first_frame, self.last_frame, self.actor, "grille")
        return compress(keys, self.first_frame, self.last_frame)

    def head_lift(self) -> list[list]:
        keys: dict[int, float] = {}
        for word in self.words:
            keys[frame_at(word["t0"], self.fps, self.lead)] = clamp(
                "head_lift", 0.3, self.actor
            )
        add_rest(keys, self.first_frame, self.last_frame, self.actor, "head_lift")
        return compress(keys, self.first_frame, self.last_frame)

    def staff_tip(self) -> list[list]:
        keys: dict[int, float] = {}
        for turn in self.turns:
            keys[frame_at(turn["start_s"], self.fps, self.lead)] = clamp(
                "staff_tip", STAFF_TIP_MAX_DEG * 0.6, self.actor
            )
        return compress(keys, self.first_frame, self.last_frame)

    def staff_lift(self) -> list[list]:
        keys: dict[int, float] = {}
        for turn in self.turns:
            keys[frame_at(turn["start_s"], self.fps, self.lead)] = clamp(
                "staff_lift", STAFF_LIFT_MAX * 0.5, self.actor
            )
        return compress(keys, self.first_frame, self.last_frame)

    def _mood_offsets(self, channel: str) -> list[tuple[int, int, float]]:
        """Mood intervals as [first_frame, last_frame, value] for one channel."""
        intervals = []
        for turn in self.turns:
            emotion = self.emotions.get(turn["i"], "neutral")
            value = mood_for(emotion).get(channel, 0.0)
            intervals.append(
                (
                    frame_at(turn["start_s"], self.fps, self.lead),
                    frame_at(turn["end_s"], self.fps, self.lead),
                    clamp(channel, value, self.actor),
                )
            )
        return intervals

    def _mood_channel(self, channel: str, blink: float = 0.0) -> list[list]:
        keys: dict[int, float] = {}
        intervals = self._mood_offsets(channel)
        for f in range(self.first_frame, self.last_frame + 1):
            value = 0.0
            for lo, hi, offset in intervals:
                if lo <= f <= hi:
                    value = offset
                    break
            if blink and f / self.fps % 4.0 < 0.1:
                value += blink
            keys[f] = clamp(channel, value, self.actor)
        return compress(keys, self.first_frame, self.last_frame)

    def monocle_iris(self) -> list[list]:
        return self._mood_channel("monocle_iris", blink=-0.5)

    def monocle_lid(self) -> list[list]:
        return self._mood_channel("monocle_lid", blink=0.5)

    def servo_a(self) -> list[list]:
        return self._mood_channel("servo_a")

    def servo_b(self) -> list[list]:
        return self._mood_channel("servo_b")

    def head_tilt(self) -> list[list]:
        return self._mood_channel("head_tilt", blink=0.0)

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


def scene_emotions_from_scene(scene: dict) -> dict[int, str]:
    """Map turn index -> mood for Ferrum beats whose emotion is a known mood."""
    result: dict[int, str] = {}
    for beat in scene.get("beats", []):
        if beat.get("actor_id") != "ferrum":
            continue
        actions = beat.get("actions") or {}
        emotion = (actions.get("emotion") or "").lower()
        # The scene's beat index is not the turn index; scene files are sparse.
        # Use the beat's start time matched by the caller through `turn_index`.
        result[beat.get("t_start", 0.0)] = emotion
    return result


def build_performance(
    cues: dict, emotions: dict[int, str] | dict[float, str] | None = None
) -> dict:
    """Build performance.json v1 from cues + optional emotion windows.

    `emotions` maps a turn index (int) or a scene time (float) to a mood name.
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
        for key, value in (emotions or {}).items():
            if isinstance(key, int):
                turn_emotions[key] = value
            else:
                for turn in cues["turns"]:
                    if turn["actor"] == "ferrum" and abs(turn["start_s"] - key) < 1e-6:
                        turn_emotions[turn["i"]] = value
        ferrum = FerrumActor(cues, turn_emotions)
        if ferrum.first_frame <= ferrum.last_frame:
            actors["ferrum"] = ferrum.build()

    return {"version": 1, "fps": fps, "actors": actors}
