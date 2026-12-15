"""Tests for the SS-PERF lip-sync timing gate (qa.sync)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from slate_stage.perform import build_performance
from slate_stage.qa.sync import (
    EASE_FRAMES,
    check_glow,
    check_onsets,
    check_speech_rest,
    check_sync,
    check_turn_content,
    frame_at,
    validate_inputs,
    value_at,
)

REPO = Path(__file__).parent.parent
CUES_PATH = REPO / "scenes" / "ep09_s02" / "cues.json"
PERF_PATH = REPO / "scenes" / "ep09_s02" / "performance.json"
FIXTURES = Path(__file__).parent / "fixtures" / "ep09_s02"


@pytest.fixture(scope="module")
def ep09_cues() -> dict:
    return json.loads(CUES_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def committed_perf() -> dict:
    """The committed artifact, not a freshly built copy."""
    return json.loads(PERF_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ep09_perf(ep09_cues: dict, committed_perf: dict) -> dict:
    assert committed_perf == build_performance(ep09_cues)
    return committed_perf


def _shift_jaw(perf: dict, frames: int) -> dict:
    """Return a copy with every Nine jaw key moved by `frames` frames."""
    out = copy.deepcopy(perf)
    out["actors"]["nine"]["jaw"] = [
        [f + frames, v] for f, v in perf["actors"]["nine"]["jaw"]
    ]
    return out


def test_committed_ep09_performance_passes(ep09_cues: dict, committed_perf: dict):
    result = check_sync(ep09_cues, committed_perf)
    assert result.passed, result.reasons
    assert result.reasons == []


def test_cli_passes_on_committed_fixture():
    result = subprocess.run(
        [sys.executable, "-m", "slate_stage.qa.sync", str(CUES_PATH), str(PERF_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout


def test_cli_json_output():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "slate_stage.qa.sync",
            str(CUES_PATH),
            str(PERF_PATH),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload == {"passed": True, "reasons": []}


def test_two_frame_shift_fails_with_turn_and_time(ep09_cues: dict, ep09_perf: dict):
    shifted = _shift_jaw(ep09_perf, 2)
    result = check_onsets(ep09_cues, shifted, tolerance=1)
    assert not result.passed
    assert any("turn" in reason and "s shape=" in reason for reason in result.reasons)
    assert any("t=" in reason for reason in result.reasons)
    # A specific shifted onset must be reported with its turn and time.
    vis = next(
        v
        for v in ep09_cues["visemes"]
        if v["actor"] == "nine" and v["shape"] == "D" and v["t0"] > 20
    )
    expected_time = f"t={vis['t0']:.3f}s"
    assert any(expected_time in reason for reason in result.reasons), result.reasons[:5]


def test_cli_two_frame_shift_exits_1(tmp_path, ep09_cues: dict, ep09_perf: dict):
    shifted = _shift_jaw(ep09_perf, 2)
    perf_path = tmp_path / "shifted.json"
    perf_path.write_text(json.dumps(shifted), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "slate_stage.qa.sync", str(CUES_PATH), str(perf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "FAIL" in result.stdout
    assert "viseme:" in result.stdout


def test_tolerance_two_accepts_two_frame_shift(ep09_cues: dict, ep09_perf: dict):
    # Explicit wider tolerance accepts the shift; proves the gate is tunable
    # and that the default-1 failure is caused by the timing window itself.
    shifted = _shift_jaw(ep09_perf, 2)
    assert check_onsets(ep09_cues, shifted, tolerance=2).passed


def test_jaw_key_inside_ferrum_turn_fails(ep09_cues: dict, ep09_perf: dict):
    """A jaw excursion during Ferrum's turn is a speech-channel violation."""
    ferrum_turn = next(t for t in ep09_cues["turns"] if t["actor"] == "ferrum")
    frame = frame_at(
        (ferrum_turn["start_s"] + ferrum_turn["end_s"]) / 2,
        ep09_cues["fps"],
        ep09_cues["lead_s"],
    )
    moved = copy.deepcopy(ep09_perf)
    jaw = moved["actors"]["nine"]["jaw"]
    jaw.append([frame, 1.0])
    jaw.sort()
    result = check_speech_rest(ep09_cues, moved)
    assert not result.passed
    assert any(
        "nine.jaw" in reason and f"frame {frame}" in reason for reason in result.reasons
    )


def test_held_optic_outside_turn_fails(ep09_cues: dict, ep09_perf: dict):
    """Reviewer probe: a glow held high past speech end with no key in the gap."""
    fps, lead = ep09_cues["fps"], ep09_cues["lead_s"]
    nine = [t for t in ep09_cues["turns"] if t["actor"] == "nine"]
    end_frame = frame_at(nine[0]["end_s"], fps, lead)
    gap_frame = frame_at(nine[1]["start_s"], fps, lead) - 5
    held = copy.deepcopy(ep09_perf)
    held["actors"]["nine"]["optic"] = [
        [f, v]
        for f, v in held["actors"]["nine"]["optic"]
        if not (end_frame < f < gap_frame)
    ]
    held["actors"]["nine"]["optic"].extend([[end_frame, 0.9], [gap_frame, 0.9]])
    held["actors"]["nine"]["optic"].sort()
    assert value_at(held["actors"]["nine"]["optic"], gap_frame - 1) == 0.9
    result = check_sync(ep09_cues, held)
    assert not result.passed
    assert any(
        "nine.optic" in reason and "departs from rest" in reason
        for reason in result.reasons
    )


def test_held_jaw_outside_turn_fails(ep09_cues: dict, ep09_perf: dict):
    """Reviewer probe: dropping a return-to-rest key leaves jaw held non-zero."""
    fps, lead = ep09_cues["fps"], ep09_cues["lead_s"]
    nine = [t for t in ep09_cues["turns"] if t["actor"] == "nine"]
    end_frame = frame_at(nine[0]["end_s"], fps, lead)
    held = copy.deepcopy(ep09_perf)
    rest = held["actors"]["nine"]["jaw"]
    # Set a non-zero value one frame before turn end and remove the
    # return-to-rest key at end, so the non-zero value is held through the gap.
    pre_end = end_frame - 1
    rest[:] = [
        [f, v]
        for f, v in rest
        if not (pre_end <= f < frame_at(nine[1]["start_s"], fps, lead))
    ]
    rest.append([pre_end, 0.7])
    rest.sort()
    assert value_at(rest, end_frame) == 0.7
    result = check_speech_rest(ep09_cues, held)
    assert not result.passed
    assert any("nine.jaw" in reason and "departs from rest" in reason for reason in result.reasons)


def test_glow_held_high_without_release_key_fails(ep09_cues: dict, ep09_perf: dict):
    """A decay check that looks only at keys in the release window would pass."""
    fps, lead = ep09_cues["fps"], ep09_cues["lead_s"]
    turn = next(t for t in ep09_cues["turns"] if t["actor"] == "ferrum")
    end = frame_at(turn["speech_end_s"], fps, lead)
    release_hi = frame_at(turn["speech_end_s"] + 0.25, fps, lead) + 1
    held = copy.deepcopy(ep09_perf)
    points = held["actors"]["ferrum"]["grille"]
    points[:] = [p for p in points if not (end <= p[0] <= release_hi)]
    points.extend([[end, 0.9], [release_hi + 1, 0.0]])
    points.sort()
    result = check_glow(ep09_cues, held)
    assert not result.passed
    assert any(
        "grille" in reason and "does not decay" in reason for reason in result.reasons
    )


def test_fps_mismatch_is_bad_input(ep09_cues: dict, ep09_perf: dict):
    wrong = copy.deepcopy(ep09_perf)
    wrong["fps"] = 30
    problem = validate_inputs(ep09_cues, wrong)
    assert problem is not None and "fps mismatch" in problem


def test_cli_fps_mismatch_exits_2(tmp_path, ep09_cues: dict, ep09_perf: dict):
    wrong = copy.deepcopy(ep09_perf)
    wrong["fps"] = 30
    perf_path = tmp_path / "wrong-fps.json"
    perf_path.write_text(json.dumps(wrong), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "slate_stage.qa.sync", str(CUES_PATH), str(perf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "fps mismatch" in result.stderr


@pytest.mark.parametrize(
    "bad",
    [
        {"version": 1},
        {"version": 1, "fps": 24, "actors": "nope"},
        {"version": 1, "fps": 24, "actors": {"nine": {"jaw": "not a list"}}},
    ],
)
def test_malformed_performance_is_bad_input(ep09_cues: dict, bad: dict):
    problem = validate_inputs(ep09_cues, bad)
    assert problem is not None


@pytest.mark.parametrize(
    "bad",
    [
        {"version": 1},
        [],
        {"version": 1, "fps": 0, "lead_s": 0.0, "turns": [], "visemes": []},
        {"version": 1, "fps": 24, "lead_s": 0.0, "turns": [{"i": 0}], "visemes": []},
    ],
)
def test_malformed_cues_is_bad_input(bad):
    problem = validate_inputs(
        bad, {"version": 1, "fps": 24, "actors": {}}
    )
    assert problem is not None


def test_cli_missing_actors_exits_2_without_traceback(tmp_path, ep09_cues: dict):
    perf_path = tmp_path / "bad.json"
    perf_path.write_text(json.dumps({"version": 1}), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "slate_stage.qa.sync", str(CUES_PATH), str(perf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "input error:" in result.stderr
    assert "Traceback" not in result.stderr


def test_missing_turn_is_detected(ep09_cues: dict, ep09_perf: dict):
    """A dropped Ferrum turn (no grille activity) is caught by turn-content."""
    dropped = copy.deepcopy(ep09_cues)
    ferrum_turn = next(t for t in dropped["turns"] if t["actor"] == "ferrum")
    perf = copy.deepcopy(ep09_perf)
    grille = perf["actors"]["ferrum"]["grille"]
    s = frame_at(ferrum_turn["start_s"], dropped["fps"], dropped["lead_s"])
    e = frame_at(ferrum_turn["end_s"], dropped["fps"], dropped["lead_s"])
    perf["actors"]["ferrum"]["grille"] = [
        [f, 0.0 if s <= f <= e else v] for f, v in grille
    ]
    result = check_turn_content(dropped, perf)
    assert not result.passed
    assert any(
        f"turn {ferrum_turn['i']}" in reason and "grille" in reason
        for reason in result.reasons
    ), result.reasons


def test_missing_nine_turn_jaw_activity_detected(ep09_cues: dict, ep09_perf: dict):
    """A dropped Nine turn in the performance is caught, not just missing cues."""
    dropped = copy.deepcopy(ep09_cues)
    nine_turn = next(t for t in dropped["turns"] if t["actor"] == "nine")
    dropped["visemes"] = [
        v
        for v in dropped["visemes"]
        if not (
            v["actor"] == "nine"
            and nine_turn["start_s"] - 1e-6 <= v["t0"] <= nine_turn["end_s"] + 1e-6
        )
    ]
    result = check_turn_content(dropped, ep09_perf)
    assert not result.passed
    assert any(f"turn {nine_turn['i']}" in reason for reason in result.reasons)


def test_dropped_nine_turn_in_performance_detected(ep09_cues: dict, ep09_perf: dict):
    """All visemes present in cues, but jaw never moves in the turn window."""
    nine_turn = next(t for t in ep09_cues["turns"] if t["actor"] == "nine")
    fps, lead = ep09_cues["fps"], ep09_cues["lead_s"]
    s = frame_at(nine_turn["start_s"], fps, lead)
    e = frame_at(nine_turn["end_s"], fps, lead)
    perf = copy.deepcopy(ep09_perf)
    perf["actors"]["nine"]["jaw"] = [
        [f, 0.0 if s <= f <= e else v] for f, v in perf["actors"]["nine"]["jaw"]
    ]
    result = check_turn_content(ep09_cues, perf)
    assert not result.passed
    assert any(
        f"turn {nine_turn['i']}" in reason and "jaw never leaves rest" in reason
        for reason in result.reasons
    ), result.reasons


def test_glow_missing_attack_is_detected(ep09_cues: dict, ep09_perf: dict):
    perf = copy.deepcopy(ep09_perf)
    perf["actors"]["nine"]["optic"] = [
        [f, 0.0] for f, _ in ep09_perf["actors"]["nine"]["optic"]
    ]
    result = check_glow(ep09_cues, perf)
    assert not result.passed
    assert any("optic" in reason and "does not rise" in reason for reason in result.reasons)


def test_glow_missing_release_is_detected(ep09_cues: dict, ep09_perf: dict):
    perf = copy.deepcopy(ep09_perf)
    perf["actors"]["ferrum"]["grille"] = [
        [f, max(v, 0.5)] for f, v in ep09_perf["actors"]["ferrum"]["grille"]
    ]
    result = check_glow(ep09_cues, perf)
    assert not result.passed
    assert any("grille" in reason and "does not decay" in reason for reason in result.reasons)


def test_ease_allowance_two_frames(ep09_cues: dict, ep09_perf: dict):
    """A one-frame departure just outside a turn is inside the ease allowance."""
    assert EASE_FRAMES == 2
    turn = next(t for t in ep09_cues["turns"] if t["actor"] == "ferrum")
    fps, lead = ep09_cues["fps"], ep09_cues["lead_s"]
    frame = frame_at(turn["end_s"], fps, lead) + 1
    moved = copy.deepcopy(ep09_perf)
    grille = moved["actors"]["ferrum"]["grille"]
    grille.append([frame, 0.2])
    grille.append([frame + EASE_FRAMES, 0.0])  # decay after the allowance
    grille.sort()
    result = check_speech_rest(ep09_cues, moved)
    assert result.passed, result.reasons


def test_idle_channels_exempt(ep09_cues: dict, ep09_perf: dict):
    """Ferrum mood/idle channels may move outside turns (no speech check)."""
    # Scene beats select moods; with all-neutral beats servo_b rests, so build
    # a mood-enriched performance to prove idle motion is not a speech failure.
    enriched = build_performance(ep09_cues, {t["i"]: "alarm" for t in ep09_cues["turns"]})
    servo = enriched["actors"]["ferrum"]["servo_b"]
    assert any(v != 0.0 for _, v in servo)
    assert check_speech_rest(ep09_cues, enriched).passed


def test_value_at_and_onset_frame():
    assert frame_at(1.0, 24, 0.5) == 36
    points = [[0, 0.0], [10, 0.5], [20, 0.0]]
    assert value_at(points, 0) == 0.0
    assert value_at(points, 15) == 0.5
    assert value_at(points, 25) == 0.0
    assert value_at(points, -1) is None


def test_rejects_bad_versions(tmp_path):
    cues_path = tmp_path / "cues.json"
    perf_path = tmp_path / "perf.json"
    cues_path.write_text(json.dumps({"version": 2}), encoding="utf-8")
    perf_path.write_text(json.dumps({"version": 1}), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "slate_stage.qa.sync", str(cues_path), str(perf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "version" in result.stderr


# --- Round-2 independent review regressions --------------------------------


def test_rest_before_first_and_after_last_turn_fails(ep09_cues: dict, ep09_perf: dict):
    """A held jaw excursion outside the first/last turn must be caught."""
    fps, lead = ep09_cues["fps"], ep09_cues["lead_s"]
    nine = [t for t in ep09_cues["turns"] if t["actor"] == "nine"]
    first_start = frame_at(nine[0]["start_s"], fps, lead)
    last_end = frame_at(nine[-1]["end_s"], fps, lead)
    moved = copy.deepcopy(ep09_perf)
    jaw = moved["actors"]["nine"]["jaw"]
    # Non-zero keys held outside the turn window, far from the other turns.
    early = first_start - 30
    late = last_end + 30
    jaw.extend([[early, 0.9], [early + 1, 0.0]])
    jaw.extend([[late, 0.9], [late + 1, 0.0]])
    jaw.sort()
    result = check_speech_rest(ep09_cues, moved)
    assert not result.passed
    assert any(f"frame {early}" in reason for reason in result.reasons), result.reasons
    assert any(f"frame {late}" in reason for reason in result.reasons), result.reasons


def test_held_glow_without_rise_fails(ep09_cues: dict, ep09_perf: dict):
    """A glow already lit at speech start is not a timely rise."""
    turn = next(t for t in ep09_cues["turns"] if t["actor"] == "nine")
    fps, lead = ep09_cues["fps"], ep09_cues["lead_s"]
    start = frame_at(turn["speech_start_s"], fps, lead)
    held = copy.deepcopy(ep09_perf)
    points = held["actors"]["nine"]["optic"]
    # Already at 0.9 well before the attack window and through it: no
    # transition from rest exists near this turn's speech start.
    points[:] = [[f, v] for f, v in points if f < start - 20]
    points.extend([[start - 20, 0.9], [start + 200, 0.9]])
    points.sort()
    result = check_glow(ep09_cues, held)
    assert not result.passed
    assert any(
        "optic" in reason and "does not rise" in reason for reason in result.reasons
    )


def test_a_only_turn_is_not_a_failure(ep09_cues: dict, ep09_perf: dict):
    """A is non-X but its jaw target is zero; a closed-jaw turn is valid."""
    cues = copy.deepcopy(ep09_cues)
    nine_turn = next(t for t in cues["turns"] if t["actor"] == "nine")
    cues["visemes"] = [
        v
        for v in cues["visemes"]
        if not (
            v["actor"] == "nine"
            and nine_turn["start_s"] - 1e-6 <= v["t0"] <= nine_turn["end_s"] + 1e-6
        )
    ]
    cues["visemes"].append(
        {
            "actor": "nine",
            "shape": "A",
            "t0": (nine_turn["start_s"] + nine_turn["end_s"]) / 2,
        }
    )
    result = check_turn_content(cues, ep09_perf)
    assert result.passed, result.reasons


def test_unsorted_frames_are_bad_input(ep09_cues: dict, ep09_perf: dict):
    reversed_keys = copy.deepcopy(ep09_perf)
    keys = reversed_keys["actors"]["ferrum"]["head_lift"]
    keys.reverse()
    problem = validate_inputs(ep09_cues, reversed_keys)
    assert problem is not None and "sorted" in problem


def test_cli_unsorted_frames_exits_2(tmp_path, ep09_cues: dict, ep09_perf: dict):
    wrong = copy.deepcopy(ep09_perf)
    keys = wrong["actors"]["ferrum"]["head_lift"]
    keys.reverse()
    perf_path = tmp_path / "unsorted.json"
    perf_path.write_text(json.dumps(wrong), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "slate_stage.qa.sync", str(CUES_PATH), str(perf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "input error" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_invalid_utf8_exits_2(tmp_path):
    bad = tmp_path / "bad-utf8.json"
    bad.write_bytes(b"\xff\xfe\x00\x01")
    result = subprocess.run(
        [sys.executable, "-m", "slate_stage.qa.sync", str(CUES_PATH), str(bad)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "input error" in result.stderr
    assert "Traceback" not in result.stderr


def test_unknown_actor_turn_is_bad_input(ep09_cues: dict, ep09_perf: dict):
    cues = copy.deepcopy(ep09_cues)
    cues["turns"].append(
        {
            "i": 99,
            "actor": "glorg",
            "start_s": 90.0,
            "end_s": 91.0,
            "speech_start_s": 90.0,
            "speech_end_s": 91.0,
        }
    )
    problem = validate_inputs(cues, ep09_perf)
    assert problem is not None and "unsupported actor" in problem


# --- SS-SLICE.3: max_offset_frames / analyze --------------------------------


def _write(tmp_path, name: str, doc: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_max_offset_frames_is_zero_for_committed_fixture(ep09_cues, ep09_perf):
    from slate_stage.qa.sync import max_offset_frames

    assert max_offset_frames(ep09_cues, ep09_perf) == 0


def test_max_offset_frames_reports_one_frame_shift(ep09_cues, ep09_perf):
    from slate_stage.qa.sync import max_offset_frames

    shifted = _shift_jaw(ep09_perf, 1)
    assert max_offset_frames(ep09_cues, shifted) == 1


def test_max_offset_frames_reports_two_frame_shift(ep09_cues, ep09_perf):
    from slate_stage.qa.sync import max_offset_frames

    shifted = _shift_jaw(ep09_perf, 2)
    assert max_offset_frames(ep09_cues, shifted) == 2


def test_max_offset_frames_not_found_is_max_search_plus_one(ep09_cues, ep09_perf):
    from slate_stage.qa.sync import max_offset_frames

    shifted = _shift_jaw(ep09_perf, 40)
    assert max_offset_frames(ep09_cues, shifted, max_search=3) == 4


def test_max_offset_frames_zero_without_nine_visemes(ep09_cues, ep09_perf):
    from slate_stage.qa.sync import max_offset_frames

    cues = copy.deepcopy(ep09_cues)
    cues["visemes"] = [v for v in cues["visemes"] if v["actor"] != "nine"]
    assert max_offset_frames(cues, ep09_perf) == 0


def test_analyze_passes_on_committed_fixture():
    from slate_stage.qa.sync import analyze

    res = analyze(CUES_PATH, PERF_PATH)
    assert res == {"passed": True, "reasons": [], "max_offset_frames": 0}


def test_analyze_fails_on_two_frame_shift(tmp_path, ep09_perf):
    from slate_stage.qa.sync import analyze

    perf_path = _write(tmp_path, "perf.json", _shift_jaw(ep09_perf, 2))
    res = analyze(CUES_PATH, perf_path)
    assert res["passed"] is False
    assert res["reasons"]
    assert res["max_offset_frames"] == 2


def test_analyze_bad_input_raises_value_error(tmp_path, ep09_cues, ep09_perf):
    from slate_stage.qa.sync import analyze

    bad = dict(ep09_cues)
    bad["version"] = 2
    cues_path = _write(tmp_path, "cues.json", bad)
    with pytest.raises(ValueError, match="version 1"):
        analyze(cues_path, PERF_PATH)


def test_max_offset_frames_reports_negative_shift(ep09_cues, ep09_perf):
    from slate_stage.qa.sync import max_offset_frames

    assert max_offset_frames(ep09_cues, _shift_jaw(ep09_perf, -1)) == 1
    assert max_offset_frames(ep09_cues, _shift_jaw(ep09_perf, -3)) == 3


def test_max_offset_frames_search_boundary(ep09_cues, ep09_perf):
    from slate_stage.qa.sync import max_offset_frames

    shifted = _shift_jaw(ep09_perf, 3)
    assert max_offset_frames(ep09_cues, shifted, max_search=3) == 3
    assert max_offset_frames(ep09_cues, shifted, max_search=2) == 3  # max_search + 1


def test_analyze_tolerance_boundary(tmp_path, ep09_perf):
    from slate_stage.qa.sync import analyze

    one = _write(tmp_path, "one.json", _shift_jaw(ep09_perf, 1))
    two = _write(tmp_path, "two.json", _shift_jaw(ep09_perf, 2))
    assert analyze(CUES_PATH, one, tolerance=1)["passed"] is True
    assert analyze(CUES_PATH, one, tolerance=0)["passed"] is False
    assert analyze(CUES_PATH, two, tolerance=1)["passed"] is False
    assert analyze(CUES_PATH, two, tolerance=2)["passed"] is True
    assert analyze(CUES_PATH, one)["max_offset_frames"] == 1


def test_analyze_negative_shift_fails_and_reports(tmp_path, ep09_perf):
    from slate_stage.qa.sync import analyze

    res = analyze(CUES_PATH, _write(tmp_path, "neg.json", _shift_jaw(ep09_perf, -2)))
    assert res["passed"] is False and res["max_offset_frames"] == 2


def test_analyze_bad_performance_raises_value_error(tmp_path, ep09_perf):
    from slate_stage.qa.sync import analyze

    bad = dict(ep09_perf)
    del bad["actors"]
    with pytest.raises(ValueError, match="actors"):
        analyze(CUES_PATH, _write(tmp_path, "perf.json", bad))
