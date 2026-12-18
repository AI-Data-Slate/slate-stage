"""Acting-map channel specification: names, units, rest values and clamps.

Everything that limits a channel lives here so the rules and the tests agree.
Values follow STYLE_GUIDE.md §6 (slate-stage epic SS-PERF §3).
"""

from __future__ import annotations

# Nine (DRONE)
NINE_JAW_SHAPES: dict[str, float] = {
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
JAW_EASE_FRAMES = 2
ACCENT_RELEASE_FRAMES = 3  # word-onset accents fall back to rest over 3 frames
OPTIC_ATTACK_S = 0.08
OPTIC_RELEASE_S = 0.25
NINE_TILT_DEG = 2.5  # accent amplitude, clamped against the limit below
NINE_PUSH_SCALE = 1.05
NINE_HOVER_PERIOD_S = 2.4
NINE_HOVER_AMPLITUDE = 0.5  # equals the hover clamp, so the bob never flat-tops

# Ferrum (ADEPT)
HEAD_TILT_MAX_DEG = 5.0
STAFF_TIP_MAX_DEG = 1.2
STAFF_LIFT_MAX = 0.018
SERVO_A_MAX_DEG = 8.0
SERVO_B_MAX_DEG = 12.0
# Ferrum idle listening sway on the lamp/servo channels (degrees, slow sine).
FERRUM_SWAY_SERVO_A_DEG = 1.0
FERRUM_SWAY_SERVO_B_DEG = 1.5
FERRUM_SWAY_PERIOD_S = 5.0
GRILLE_ATTACK_S = OPTIC_ATTACK_S
GRILLE_RELEASE_S = OPTIC_RELEASE_S

# Channel units, rest values and accepted ranges (documented in
# docs/PERFORMANCE_FORMAT.md). Speech channels are at rest outside turns;
# idle channels (hover, blink, breath, idle sway) are exempt.
CHANNEL_SPECS: dict[str, dict[str, dict]] = {
    "nine": {
        "jaw": {"unit": "0..1 open", "rest": 0.0, "min": 0.0, "max": 1.0, "speech": True},
        "optic": {"unit": "0..1 intensity", "rest": 0.0, "min": 0.0, "max": 1.0, "speech": True},
        "hover": {"unit": "units bob", "rest": 0.0, "min": -0.5, "max": 0.5, "speech": False},
        "tilt": {
            "unit": "degrees",
            "rest": 0.0,
            "min": -HEAD_TILT_MAX_DEG,
            "max": HEAD_TILT_MAX_DEG,
            "speech": False,
        },
        "push": {"unit": "scale", "rest": 1.0, "min": 1.0, "max": NINE_PUSH_SCALE, "speech": False},
    },
    "ferrum": {
        "grille": {"unit": "0..1 fill", "rest": 0.0, "min": 0.0, "max": 1.0, "speech": True},
        **{
            f"grille_b{i}": {
                "unit": "0..1 strength", "rest": 0.0, "min": 0.0, "max": 1.0, "speech": True
            }
            for i in range(4)
        },
        "head_lift": {"unit": "0..1 lift", "rest": 0.0, "min": 0.0, "max": 1.0, "speech": True},
        "staff_tip": {
            "unit": "degrees",
            "rest": 0.0,
            "min": -STAFF_TIP_MAX_DEG,
            "max": STAFF_TIP_MAX_DEG,
            "speech": False,
        },
        "staff_lift": {
            "unit": "fraction",
            "rest": 0.0,
            "min": 0.0,
            "max": STAFF_LIFT_MAX,
            "speech": False,
        },
        "monocle_iris": {"unit": "0..1 iris", "rest": 0.7, "min": 0.0, "max": 1.0, "speech": False},
        "monocle_lid": {
            "unit": "0..1 closed",
            "rest": 0.0,
            "min": 0.0,
            "max": 1.0,
            "speech": False,
        },
        "servo_a": {
            "unit": "degrees",
            "rest": 0.0,
            "min": -SERVO_A_MAX_DEG,
            "max": SERVO_A_MAX_DEG,
            "speech": False,
        },
        "servo_b": {
            "unit": "degrees",
            "rest": 0.0,
            "min": -SERVO_B_MAX_DEG,
            "max": SERVO_B_MAX_DEG,
            "speech": False,
        },
        "head_tilt": {
            "unit": "degrees",
            "rest": 0.0,
            "min": -HEAD_TILT_MAX_DEG,
            "max": HEAD_TILT_MAX_DEG,
            "speech": False,
        },
    },
}

# Mood presets: additive offsets from neutral for Ferrum's idle channels.
# alarm: iris wide, lamp up (servo_b), staff pulled in (negative lift).
# smug: half-lid, head cocked.  droop: half-lid, lamp down and dim.
MOODS: dict[str, dict[str, float]] = {
    "neutral": {},
    "alarm": {"monocle_iris": 0.25, "servo_b": 6.0, "staff_lift": -0.004, "staff_tip": -0.6},
    "smug": {"monocle_lid": 0.5, "head_tilt": 4.0, "servo_a": 3.0},
    "droop": {"monocle_lid": 0.5, "servo_b": -6.0, "monocle_iris": -0.2},
}


def clamp(channel: str, value: float, actor: str) -> float:
    """Clamp `value` to the channel's accepted range, rounded to 4 dp."""
    spec = CHANNEL_SPECS[actor][channel]
    return round(max(spec["min"], min(spec["max"], value)), 4)


def mood_for(emotion: str | None) -> dict[str, float]:
    """Map a scene beat emotion to a mood preset; unknown -> neutral."""
    name = (emotion or "").strip().lower()
    return MOODS.get(name, MOODS["neutral"])
