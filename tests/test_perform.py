"""Tests for the SS-PERF acting map: table, clamps, determinism, rest, moods."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

from slate_stage.cues import build_cues
from slate_stage.perform import build_performance, clamp, mood_for
from slate_stage.perform.actors import scene_emotions_from_scene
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


def test_onset_frame_carries_shape_target(tmp_path):
    cues = make_cues(tmp_path)
    perf = build_performance(cues)
    nine = perf["actors"]["nine"]
    vis = next(v for v in cues["visemes"] if v["actor"] == "nine" and v["shape"] != "X")
    onset = frame_at(vis["t0"], cues["fps"], cues["lead_s"])
    assert value_at(nine["jaw"], onset) == NINE_JAW_SHAPES[vis["shape"]]


def test_clamps_fuzz_extremes():
    import random

    rng = random.Random(20261211)
    for _ in range(100):
        huge = rng.choice([1e6, 1e12, 1e100, -1e12, float("inf"), float("-inf")])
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
                assert spec["min"] - 1e-9 <= value <= spec["max"] + 1e-9, (
                    actor,
                    name,
                    frame,
                    value,
                )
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
            if not spec["speech"] or (
                name in {"grille_b0", "grille_b1", "grille_b2", "grille_b3"}
                and name not in channels
            ):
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
    # Neutral carries only the idle sway; alarm adds its mood offset on top of it.
    sway = value_at(neutral["actors"]["ferrum"]["servo_b"], f)
    assert abs(sway) <= 1.5
    assert abs(value_at(alarm["actors"]["ferrum"]["servo_b"], f) - sway - 6.0) < 1e-3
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


def test_jaw_holds_shape_until_next_onset(tmp_path):
    cues = make_cues(tmp_path)
    nine = build_performance(cues)["actors"]["nine"]
    visemes = sorted((v for v in cues["visemes"] if v["actor"] == "nine"), key=lambda v: v["t0"])
    fps, lead = cues["fps"], cues["lead_s"]
    for vis in visemes:
        onset = frame_at(vis["t0"], fps, lead)
        assert value_at(nine["jaw"], onset) == NINE_JAW_SHAPES[vis["shape"]]
    # A frame inside a later turn holds the last shape, not an instant drop.
    first_turn_end = next(t["end_s"] for t in cues["turns"] if t["actor"] == "nine")
    second_turn = next(
        t for t in cues["turns"] if t["actor"] == "nine" and t["start_s"] > first_turn_end
    )
    mid_turn = (second_turn["start_s"] + second_turn["end_s"]) / 2
    mid = frame_at(mid_turn, fps, lead)
    last_shape = max((v for v in visemes if v["t0"] <= mid_turn), key=lambda v: v["t0"])
    assert value_at(nine["jaw"], mid) == NINE_JAW_SHAPES[last_shape["shape"]]


def test_onset_ease_is_a_ramp_not_a_sawtooth(tmp_path):
    cues = make_cues(tmp_path)
    nine = build_performance(cues)["actors"]["nine"]
    vis = next(v for v in cues["visemes"] if v["actor"] == "nine" and v["shape"] == "D")
    onset = frame_at(vis["t0"], cues["fps"], cues["lead_s"])
    before = value_at(nine["jaw"], onset - 1)
    at = value_at(nine["jaw"], onset)
    after = value_at(nine["jaw"], onset + 1)
    assert before < at == NINE_JAW_SHAPES["D"]
    assert after == at  # ease completed at the onset; no dip afterwards


def test_push_active_during_turn_and_rest_after(tmp_path):
    cues = make_cues(tmp_path)
    nine = build_performance(cues)["actors"]["nine"]
    turn = next(t for t in cues["turns"] if t["actor"] == "nine")
    start = frame_at(turn["start_s"], cues["fps"], cues["lead_s"])
    end = frame_at(turn["end_s"], cues["fps"], cues["lead_s"])
    assert value_at(nine["push"], start) == 1.05
    assert value_at(nine["push"], (start + end) // 2) == 1.05
    assert value_at(nine["push"], min(end + 1, nine["push"][-1][0])) == 1.0
    assert nine["push"][-1][1] == 1.0


def test_monocle_iris_rest_blink_and_moods(tmp_path):
    cues = make_cues(tmp_path)
    neutral = build_performance(cues)["actors"]["ferrum"]
    assert value_at(neutral["monocle_iris"], neutral["monocle_iris"][0][0]) == 0.7
    assert any(v < 0.7 for _, v in neutral["monocle_iris"])  # blink dips visible
    alarm = build_performance(cues, {1: "alarm"})["actors"]["ferrum"]
    droop = build_performance(cues, {1: "droop"})["actors"]["ferrum"]
    assert max(v for _, v in alarm["monocle_iris"]) > 0.7
    assert min(v for _, v in droop["monocle_iris"]) < 0.7
    # Alarm's staff offsets are applied even though staff_lift is clamped at 0.
    staff = build_performance(cues, {1: "alarm"})["actors"]["ferrum"]["staff_tip"]
    baseline = next(v for f, v in neutral["staff_tip"] if f == staff[0][0])
    assert staff[0][1] < baseline  # alarm pulls the staff in


def test_scene_emotion_time_mapping(tmp_path):
    cues = make_cues(tmp_path)
    scene = {
        "beats": [
            {
                "actor_id": "ferrum",
                "t_start": cues["turns"][1]["start_s"] + 0.05,
                "actions": {"emotion": "ALARM"},
            },
            {"actor_id": "nine", "t_start": 0.0, "actions": {"emotion": "smug"}},
        ]
    }
    emotions = scene_emotions_from_scene(scene)
    perf = build_performance(cues, emotions)
    turn = cues["turns"][1]
    frame = frame_at(turn["start_s"], cues["fps"], cues["lead_s"])
    assert value_at(perf["actors"]["ferrum"]["servo_b"], frame) > 0.0
    # A YAML integer beat time must be treated as seconds, not a turn index.
    int_scene = {"beats": [{"actor_id": "ferrum", "t_start": 1, "actions": {"emotion": "alarm"}}]}
    int_emotions = scene_emotions_from_scene(int_scene)
    assert list(int_emotions) == ["1.0"]


def test_speech_channels_rest_in_gaps(tmp_path):
    cues = make_cues(tmp_path)
    perf = build_performance(cues)
    turns = sorted(cues["turns"], key=lambda t: t["start_s"])
    for actor, channels in perf["actors"].items():
        own = [t for t in turns if t["actor"] == actor]
        for name, spec in CHANNEL_SPECS[actor].items():
            if not spec["speech"] or (
                name in {"grille_b0", "grille_b1", "grille_b2", "grille_b3"}
                and name not in channels
            ):
                continue
            points = channels[name]
            for a, b in zip(own, own[1:], strict=False):
                if a["actor"] != b["actor"]:
                    continue
                gap = frame_at((a["end_s"] + b["start_s"]) / 2, cues["fps"], cues["lead_s"])
                if points[0][0] <= gap <= points[-1][0]:
                    assert value_at(points, gap) == spec["rest"], (actor, name, gap)


def test_envelope_pulse_stays_local(tmp_path):
    cues = make_cues(tmp_path)
    turn = next(t for t in cues["turns"] if t["actor"] == "nine")
    env = cues["envelope"]["nine"]
    env[:] = [0.0] * 1200
    pulse_at = turn["speech_start_s"] + 0.5
    env[int(pulse_at * 100)] = 1.0
    optic = build_performance(cues)["actors"]["nine"]["optic"]
    fps, lead = cues["fps"], cues["lead_s"]
    at = frame_at(pulse_at, fps, lead)
    early = frame_at(turn["speech_start_s"] + 0.1, fps, lead)
    assert value_at(optic, at) > 0.0
    assert value_at(optic, early) == 0.0  # a short pulse stays short


def test_accents_retrigger(tmp_path):
    cues = make_cues(tmp_path)
    perf = build_performance(cues)
    for actor, channel in (("nine", "tilt"), ("ferrum", "head_lift")):
        points = perf["actors"][actor][channel]
        assert any(v > 0.0 for _, v in points)
        # Accents decay between words instead of holding for the whole turn.
        assert any(v == 0.0 for _, v in points)


def test_idle_blink_outside_turns(tmp_path):
    cues = make_cues(tmp_path)
    perf = build_performance(cues)["actors"]["ferrum"]
    turns = [t for t in cues["turns"] if t["actor"] == "ferrum"]
    fps, lead = cues["fps"], cues["lead_s"]
    gaps = [
        f
        for f in range(perf["monocle_iris"][0][0], perf["monocle_iris"][-1][0])
        if not any(
            frame_at(t["start_s"], fps, lead) <= f <= frame_at(t["end_s"], fps, lead) for t in turns
        )
    ]
    assert gaps
    assert any(
        value_at(perf["monocle_iris"], f) < 0.7 and value_at(perf["monocle_lid"], f) > 0.0
        for f in gaps
    )


def test_cli_rejects_unsupported_version(tmp_path):
    cues = make_cues(tmp_path)
    cues["version"] = 2
    path = tmp_path / "cues.json"
    path.write_text(json.dumps(cues), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "slate_stage.perform", str(path), "--out", str(tmp_path / "p.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "version" in result.stderr
    assert not (tmp_path / "p.json").exists()


def _synthetic_cues(fps: int = 24) -> dict:
    return {
        "version": 1,
        "fps": fps,
        "lead_s": 0.0,
        "turns": [
            {
                "i": 0,
                "actor": "nine",
                "start_s": 0.0,
                "end_s": 2.0,
                "speech_start_s": 0.0,
                "speech_end_s": 2.0,
            }
        ],
        "visemes": [],
        "words": [],
        "envelope": {"rate": 100, "nine": [], "ferrum": []},
    }


def test_adjacent_viseme_onset_not_overwritten():
    cues = _synthetic_cues()
    cues["visemes"] = [
        {"actor": "nine", "t0": 5 / 24, "t1": 6 / 24, "shape": "B"},
        {"actor": "nine", "t0": 6 / 24, "t1": 7 / 24, "shape": "D"},
    ]
    jaw = build_performance(cues)["actors"]["nine"]["jaw"]
    assert value_at(jaw, 5) == 0.25  # B's real onset wins over D's ramp
    assert value_at(jaw, 6) == 1.0


def test_later_turn_ramp_stays_inside_turn():
    cues = _synthetic_cues()
    cues["turns"].append(
        {
            "i": 1,
            "actor": "nine",
            "start_s": 10.0,
            "end_s": 12.0,
            "speech_start_s": 10.0,
            "speech_end_s": 12.0,
        }
    )
    cues["visemes"] = [
        {"actor": "nine", "t0": 0.5, "t1": 1.0, "shape": "B"},
        {"actor": "nine", "t0": 10.0, "t1": 11.0, "shape": "D"},
    ]
    jaw = build_performance(cues)["actors"]["nine"]["jaw"]
    assert value_at(jaw, 239) == 0.0  # rest before turn 2
    assert value_at(jaw, 240) == 1.0


def _two_host_cues(nine: tuple[float, float], ferrum: tuple[float, float], duration: float):
    cues = _synthetic_cues()
    cues["turns"] = [
        {
            "i": i,
            "actor": actor,
            "start_s": span[0],
            "end_s": span[1],
            "speech_start_s": span[0],
            "speech_end_s": span[1],
        }
        for i, (actor, span) in enumerate((("nine", nine), ("ferrum", ferrum)))
    ]
    cues["duration"] = duration
    return cues


def _distinct(points: list[list], lo: int, hi: int) -> set[float]:
    return {value_at(points, f) for f in range(lo, hi + 1)}


def test_idle_curves_span_whole_scene():
    for nine, ferrum in (((0.0, 10.0), (10.0, 20.0)), ((10.0, 20.0), (0.0, 10.0))):
        cues = _two_host_cues(nine, ferrum, 22.0)
        perf = build_performance(cues)["actors"]
        last = frame_at(22.0, 24, 0.0)
        for actor, span in (("nine", nine), ("ferrum", ferrum)):
            first_own = frame_at(span[0], 24, 0.0)
            last_own = frame_at(span[1], 24, 0.0)
            idle = ["hover"] if actor == "nine" else ["servo_a", "servo_b"]
            for name in idle:
                points = perf[actor][name]
                assert points[0][0] == 0 and points[-1][0] == last, (actor, name)
                if first_own > 1:
                    assert len(_distinct(points, 0, first_own - 1)) > 1, (actor, name, "pre")
                assert len(_distinct(points, last_own + 1, last)) > 1, (actor, name, "post")
            for name, spec in CHANNEL_SPECS[actor].items():
                if not spec["speech"] or name not in perf[actor]:
                    continue  # optional grille bands are only emitted when supplied
                pts = perf[actor][name]
                for f in list(range(0, first_own)) + list(range(last_own + 1, last + 1)):
                    if pts[0][0] <= f <= pts[-1][0]:
                        assert value_at(pts, f) == spec["rest"], (actor, name, f)


def test_ferrum_moves_in_short_listening_window():
    cues = _two_host_cues((0.0, 2.0), (2.0, 3.0), 4.0)
    perf = build_performance(cues)["actors"]["ferrum"]
    window = range(0, frame_at(2.0, 24, 0.0) - 1)  # 47 frames, under the 4 s blink period
    for name in ("servo_a", "servo_b"):
        assert len({value_at(perf[name], f) for f in window}) > 1, name
        spec = CHANNEL_SPECS["ferrum"][name]
        assert all(spec["min"] <= v <= spec["max"] for _, v in perf[name])


def test_ferrum_sway_has_no_snap_at_turn_edges():
    cues = _two_host_cues((0.0, 6.0), (6.0, 12.0), 14.0)
    perf = build_performance(cues)["actors"]["ferrum"]
    last = frame_at(14.0, 24, 0.0)
    for name, amp in (("servo_a", 1.0), ("servo_b", 1.5)):
        steps = [abs(value_at(perf[name], f + 1) - value_at(perf[name], f)) for f in range(0, last)]
        assert max(steps) <= amp * 2 * math.pi / (5.0 * 24) + 3e-4, name  # + 4-decimal rounding


def test_ferrum_sway_under_mood_continues_across_turn_edge():
    cues = _two_host_cues((0.0, 6.0), (6.0, 12.0), 14.0)
    perf = build_performance(cues, {1: "alarm"})["actors"]["ferrum"]
    offset = mood_for("alarm")["servo_b"]
    start = frame_at(6.0, 24, 0.0)
    step = value_at(perf["servo_b"], start) - value_at(perf["servo_b"], start - 1)
    assert abs(step - offset) <= 0.1  # only the mood offset, no sway reset


def test_idle_blink_not_keyed_at_scene_start():
    cues = _two_host_cues((0.0, 10.0), (10.0, 20.0), 22.0)
    perf = build_performance(cues)["actors"]["ferrum"]
    for name in ("monocle_iris", "monocle_lid"):
        rest = CHANNEL_SPECS["ferrum"][name]["rest"]
        assert {value_at(perf[name], f) for f in range(0, 4 * 24)} == {rest}, name


def test_scene_span_uses_duration_beyond_last_turn():
    from slate_stage.perform.actors import scene_span

    cues = _two_host_cues((0.0, 2.0), (2.0, 3.0), 9.0)
    assert scene_span(cues) == (0, frame_at(9.0, 24, 0.0))
    cues["duration"] = 1.0  # shorter than the turns: last turn end wins
    assert scene_span(cues) == (0, frame_at(3.0, 24, 0.0))


def test_scene_span_ignores_non_finite_duration():
    from slate_stage.perform.actors import scene_span

    for bad in (float("nan"), float("inf"), -1.0, True, None, "9"):
        cues = _two_host_cues((0.0, 2.0), (2.0, 3.0), 9.0)
        cues["duration"] = bad
        assert scene_span(cues) == (0, frame_at(3.0, 24, 0.0)), bad


def test_full_scene_idle_deterministic():
    cues = _two_host_cues((0.0, 10.0), (10.0, 20.0), 22.0)
    a = json.dumps(build_performance(cues), sort_keys=True)
    b = json.dumps(build_performance(cues), sort_keys=True)
    assert a == b


def test_turnless_actor_still_omitted():
    perf = build_performance(_synthetic_cues())
    assert list(perf["actors"]) == ["nine"]
