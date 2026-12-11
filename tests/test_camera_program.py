"""Pure-Python tests for the camera program shared by director and QA captions."""

from __future__ import annotations

from pathlib import Path

import pytest
from slate_stage.qa.contact_sheet import select_keyframes

from slate_stage.camera_program import camera_state_at
from slate_stage.validate import load_scene


@pytest.fixture(scope="module")
def sample():
    scene, errors = load_scene(Path("scenes/sample.yaml"))
    assert not errors
    assert scene is not None
    return scene


def test_right_station_at_eight_seconds(sample):
    state = camera_state_at(sample, 8.0)
    assert state.setup_id == "right_station"
    assert state.position[0] == pytest.approx(2.0)


def test_move_midpoint_interpolates_position(sample):
    state = camera_state_at(sample, 5.0)
    assert state.move_progress == pytest.approx(0.5)
    assert state.position[0] == pytest.approx(0.0)
    assert "50%" in state.setup_id


def test_beat_cut_uses_actor_setup(sample):
    assert camera_state_at(sample, 0.0).setup_id == "left_station"
    assert camera_state_at(sample, 10.0).setup_id == "left_station"


def test_zero_rotation_uses_stub_y_offset(sample):
    for t in (0.0, 5.0, 8.0):
        assert camera_state_at(sample, t).position[1] == pytest.approx(-8.0)


def test_interpolation_is_linear_over_move(sample):
    early = camera_state_at(sample, 3.5)  # 25% of the 2..8 move
    late = camera_state_at(sample, 6.5)  # 75%
    assert early.position[0] == pytest.approx(-1.0)
    assert late.position[0] == pytest.approx(1.0)


def test_contact_sheet_captions_match_rendered_program(sample):
    captions = [(kf.t, kf.setup_id) for kf in select_keyframes(sample)]
    assert captions == [
        (0.0, "left_station"),
        (4.0, "moving 33%"),
        (5.0, "moving 50%"),
        (8.0, "right_station"),
        (10.0, "left_station"),
    ]
    assert camera_state_at(sample, 8.0).position[0] == pytest.approx(2.0)
