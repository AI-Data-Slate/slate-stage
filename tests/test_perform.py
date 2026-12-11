"""Tests for the SS-PERF acting map: table, clamps, determinism, rest, moods."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from slate_stage.cues import build_cues
from slate_stage.perform import build_performance, clamp, mood_for
from slate_stage.perform.channels import (
    CHANNEL_SPECS,
    HEAD_TILT_MAX_DEG,
    NINE_JAW_SHAPES,
    SERVO_A_MAX_DEG,
    SERVO_B_MAX_DEG,
    STAFF_LIFT_MAX,
    STAFF_TIP_MAX_DEG,
)
from slate_stage.perform.curves import frame_at

FIXTURES = Path(__file__).parent / "fixtures" / "ep09_s02"


def make_cues(tmp_path: Path, *, lead: float = 0.0, fps: int = 24) -> dict:
    wav = tmp_path / "scene.wav"
    with __import__("wave").open(str(wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)
        out.writeframes(b"\x00\x00" * 2400)
    rhubarb = json.loads((FIXTURES / "rhubarb_turn1.json").read_text(encoding="utf-8"))
    rhubarb2 = json.loads((FIXTURES / "rhubarb_turn2.json").read_text(encoding="utf-8"))
    cues = build_cues(
        timings_path=FIXTURES / "scene_02.timings.json",
        words_path=FIXTURES / "scene_02.words.json",
        wav_path=wav,
        rhubarb_by_turn={0: rhubarb, 1: rhubarb2},
        lead_s=lead,
        fps=fps,
    )
    # Nonzero envelope for the visual channels: peaks in each turn.
    for actor in ("nine", "ferrum"):
        env = cues["envelope"][actor]
        for turn in cues["turns"]:
            if turn["actor"] != actor:
                continue
            lo = int(turn["speech_start_s"] * 100)
            hi = int(turn["speech_end_s"] * 100)
            for i in range(lo, min(hi + 1, len(env))):
                env[i] = 0.5
    return cues


def value_at(points: list[list], frame: int) -> float:
    value = 0.0
    for f, v in points:
        if f <= frame:
            value = v
        else:
            break
    return value


def test_rhubarb_shape_table():
    assert NINE_JAW_SHAPES == {
        "X": 0.0, "A": 0.0, "B": 0.25, "C": 0.5,
        "D": 1.0, "E": 0.6, "F": 0.3, "G": 0.2, "H": 0.45,
    }


def test_onset_frame_carries_shape_target(tmp_path):
    cues = make_cues(tmp_path)
    perf = build_performance(cues)
    nine = perf["actors"]["nine"]
    vis = next(v for v in cues["visemes"] if v["actor"] == "nine" and v["shape"] != "X")
    onset = frame_at(vis["t0"], cues["fps"], cues["lead_s"])
    assert value_at(nine["jaw"], onset) == NINE_JAW_SHAPES[vis["shape"]]


def test_clamps_fuzz_extremes():
    for _ in range(100):
        huge = 1e12
        assert clamp("head_tilt", huge, "ferrum") <= HEAD_TILT_MAX_DEG
        assert clamp("head_tilt", -huge, "ferrum") >= -HEAD_TILT_MAX_DEG
        assert clamp("staff_tip", huge, "ferrum") <= STAFF_TIP_MAX_DEG
        assert clamp("staff_tip", -huge, "ferrum") >= -STAFF_TIP_MAX_DEG
        assert clamp("staff_lift", huge, "ferrum") <= STAFF_LIFT_MAX
        assert clamp("servo_a", huge, "ferrum") <= SERVO_A_MAX_DEG
        assert clamp("servo_b", -huge, "ferrum") >= -SERVO_B_MAX_DEG
        assert clamp("jaw", huge, "nine") <= 1.0
        assert clamp("jaw", -huge, "nine") >= 0.0


def test_all_channels_respect_clamps(tmp_path):
    cues = make_cues(tmp_path)
    perf = build_performance(cues, {1: "alarm", 3: "smug", 5: "droop", 7: "weird"})
    for actor, channels in perf["actors"].items():
        for name, points in channels.items():
            spec = CHANNEL_SPECS[actor][name]
            for frame, value in points:
                assert (
                    spec["min"] - 1e-9 <= value <= spec["max"] + 1e-9
                ), (actor, name, frame, value)
                assert isinstance(frame, int)


def test_determinism_two_runs(tmp_path):
    cues = make_cues(tmp_path)
    a = json.dumps(build_performance(cues), sort_keys=True, separators=(",", ":"))
    b = json.dumps(build_performance(cues), sort_keys=True, separators=(",", ":"))
    assert a == b


def test_speech_rest_outside_turns(tmp_path):
    cues = make_cues(tmp_path)
    perf = build_performance(cues)
    for actor, channels in perf["actors"].items():
        for name, spec in CHANNEL_SPECS[actor].items():
            if not spec["speech"]:
                continue
            points = channels[name]
            turn = cues["turns"][0]
            if turn["actor"] != actor:
                turn = next(t for t in cues["turns"] if t["actor"] == actor)
            before = frame_at(turn["start_s"], cues["fps"], cues["lead_s"]) - 1
            if before >= points[0][0]:
                assert value_at(points, before) == spec["rest"], (actor, name)
            assert points[-1][1] == spec["rest"], (actor, name)


def test_mood_selection(tmp_path):
    cues = make_cues(tmp_path)
    neutral = build_performance(cues)
    alarm = build_performance(cues, {1: "alarm"})
    ferrum_turn = next(t for t in cues["turns"] if t["actor"] == "ferrum" and t["i"] == 1)
    f = frame_at(ferrum_turn["start_s"], cues["fps"], cues["lead_s"])
    assert value_at(alarm["actors"]["ferrum"]["servo_b"], f) > 0.0
    assert value_at(neutral["actors"]["ferrum"]["servo_b"], f) == 0.0
    assert mood_for("ALARM") == mood_for("alarm")
    assert mood_for("unknown") == mood_for(None)


def test_cli_roundtrip_and_byte_identical(tmp_path):
    cues = make_cues(tmp_path)
    cues_path = tmp_path / "cues.json"
    cues_path.write_text(json.dumps(cues), encoding="utf-8")
    out1, out2 = tmp_path / "p1.json", tmp_path / "p2.json"
    for out in (out1, out2):
        result = subprocess.run(
            [sys.executable, "-m", "slate_stage.perform", str(cues_path), "--out", str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
    assert out1.read_bytes() == out2.read_bytes()
    perf = json.loads(out1.read_text(encoding="utf-8"))
    assert perf["version"] == 1
    assert "nine" in perf["actors"] and "ferrum" in perf["actors"]


def test_first_and_last_key_present(tmp_path):
    cues = make_cues(tmp_path)
    perf = build_performance(cues)
    for actor, channels in perf["actors"].items():
        for name, points in channels.items():
            assert points, (actor, name)
            assert all(isinstance(p, list) and len(p) == 2 for p in points)
            assert all(a[0] < b[0] for a, b in zip(points, points[1:], strict=False))
