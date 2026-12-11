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
    value_at,
)

REPO = Path(__file__).parent.parent
CUES_PATH = REPO / "scenes" / "ep09_s02" / "cues.json"
FIXTURES = Path(__file__).parent / "fixtures" / "ep09_s02"


@pytest.fixture(scope="module")
def ep09_cues() -> dict:
    return json.loads(CUES_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ep09_perf(ep09_cues: dict) -> dict:
    return build_performance(ep09_cues)


def _shift_jaw(perf: dict, frames: int) -> dict:
    """Return a copy with every Nine jaw key moved by `frames` frames."""
    out = copy.deepcopy(perf)
    out["actors"]["nine"]["jaw"] = [
        [f + frames, v] for f, v in perf["actors"]["nine"]["jaw"]
    ]
    return out


def test_committed_ep09_performance_passes(ep09_cues: dict, ep09_perf: dict):
    result = check_sync(ep09_cues, ep09_perf)
    assert result.passed, result.reasons
    assert result.reasons == []


def test_cli_passes_on_committed_fixture(tmp_path, ep09_cues: dict, ep09_perf: dict):
    perf_path = tmp_path / "performance.json"
    perf_path.write_text(json.dumps(ep09_perf), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "slate_stage.qa.sync", str(CUES_PATH), str(perf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout


def test_cli_json_output(tmp_path, ep09_perf: dict):
    perf_path = tmp_path / "performance.json"
    perf_path.write_text(json.dumps(ep09_perf), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "slate_stage.qa.sync", str(CUES_PATH), str(perf_path), "--json"],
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
        v for v in ep09_cues["visemes"]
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
        f"nine.jaw=1.0 at frame {frame}" in reason for reason in result.reasons
    ), result.reasons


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


def test_missing_nine_turn_visemes_detected(ep09_cues: dict, ep09_perf: dict):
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
    grille.sort()
    assert check_speech_rest(ep09_cues, moved).passed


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
