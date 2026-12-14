"""Pure-Python tests for the camera program shared by director and QA captions."""

from __future__ import annotations

from pathlib import Path

import pytest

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



def test_beat_setup_id_overrides_the_actor_setup(sample):
    raw = sample.model_copy(deep=True)
    raw.beats[0].setup_id = "right_station"  # nine_intro: nine is normally left_station
    assert camera_state_at(raw, 0.0).setup_id == "right_station"
    assert camera_state_at(raw, 10.0).setup_id == "left_station"  # other beats unchanged


def test_beat_without_setup_id_keeps_the_actor_setup(sample):
    assert all(b.setup_id is None for b in sample.beats)
    assert camera_state_at(sample, 0.0).setup_id == "left_station"
