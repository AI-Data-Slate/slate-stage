"""Camera optics: schema fields, camera program state, projection with optics."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from slate_stage.camera_program import STUB_Y, active_setup, camera_state_at
from slate_stage.qa.geometry import (
    FOCAL_MM,
    actor_boxes,
    camera_basis,
    hfov_deg,
    project,
)
from slate_stage.schema import Scene


def _scene(setups, moves=(), beats=None, cast=None):
    return Scene.model_validate(
        {
            "meta": {"fps": 24, "resolution": [1920, 1080], "aspect": "16:9"},
            "cast": cast
            or [
                {
                    "id": "nine",
                    "rig_ref": "skull_mk3",
                    "setup_id": setups[0]["id"] if setups else "x",
                    "facing": "right",
                }
            ],
            "setups": setups,
            "beats": beats
            or [
                {
                    "id": "b",
                    "t_start": 0.0,
                    "t_end": 10.0,
                    "actor_id": "nine",
                    "actions": {},
                }
            ],
            "camera_moves": list(moves),
            "audio": {"stems": [], "cues_ref": "x/cues.json"},
        }
    )


def _setup(sid, **kw):
    d = {"id": sid, "set_ref": "r", "camera_pos": [0, -8, 1.35], "camera_rotation": [90, 0, 0]}
    d.update(kw)
    return d


A = _setup("a", camera_lens_mm=50.0, camera_shift=[0.0, 0.0], camera_fstop=2.8, camera_focus_m=8.0)
B = _setup("b", camera_lens_mm=150.0, camera_shift=[1.0, 0.4], camera_fstop=5.6, camera_focus_m=9.0)
MOVE = {
    "id": "m",
    "setup_id": "a",
    "target_setup_id": "b",
    "t_start": 2.0,
    "t_end": 6.0,
}


def test_setup_defaults():
    s = Scene.model_validate(_scene([_setup("a")]).model_dump()).setups[0]
    assert s.camera_lens_mm == 50.0
    assert tuple(s.camera_shift) == (0.0, 0.0)
    assert s.camera_fstop == 0.0 and s.camera_focus_m == 0.0


def test_lens_must_be_positive():
    with pytest.raises(ValidationError):
        _scene([_setup("a", camera_lens_mm=0)])


def test_lens_below_blender_minimum_rejected():
    with pytest.raises(ValidationError):
        _scene([_setup("a", camera_lens_mm=0.5)])


def test_fstop_needs_focus_distance():
    with pytest.raises(ValidationError):
        _scene([_setup("a", camera_fstop=2.8)])
    _scene([_setup("a", camera_fstop=2.8, camera_focus_m=3.0)])


def test_camera_state_defaults_without_optics():
    st = camera_state_at(_scene([_setup("a")]), 1.0)
    assert (st.lens_mm, st.shift, st.fstop, st.focus_m) == (50.0, (0.0, 0.0), 0.0, 0.0)


def test_camera_state_carries_setup_optics():
    st = camera_state_at(_scene([B]), 1.0)
    assert st.lens_mm == 150.0
    assert st.shift == (1.0, 0.4)
    assert (st.fstop, st.focus_m) == (5.6, 9.0)


def test_no_setups_defaults():
    st = camera_state_at(
        _scene([], cast=[{"id": "n", "rig_ref": "skull_mk3", "setup_id": "x", "facing": "right"}]),
        1.0,
    )
    assert st.setup_id == "—"
    assert st.lens_mm == 50.0 and st.fstop == 0.0


def test_move_interpolates_lens_and_shift_not_dof():
    sc = _scene([A, B], [MOVE])
    st = camera_state_at(sc, 4.0)  # alpha 0.5
    assert st.setup_id == "moving 50%"
    assert math.isclose(st.lens_mm, 100.0)
    assert st.shift == pytest.approx((0.5, 0.2))
    # DOF comes from the start setup while the move runs.
    assert (st.fstop, st.focus_m) == (2.8, 8.0)


def test_move_end_uses_target_optics():
    st = camera_state_at(_scene([A, B], [MOVE]), 6.0)
    assert st.setup_id == "b"
    assert st.lens_mm == 150.0
    assert (st.fstop, st.focus_m) == (5.6, 9.0)


def test_active_setup_during_and_after_move():
    sc = _scene([A, B], [MOVE])
    assert active_setup(sc, 0.0).id == "a"
    assert active_setup(sc, 2.0).id == "a"
    assert active_setup(sc, 5.99).id == "a"
    assert active_setup(sc, 6.0).id == "b"


def test_active_setup_without_move_follows_beat_then_first():
    sc = _scene(
        [A, B],
        beats=[
            {"id": "b1", "t_start": 0.0, "t_end": 2.0, "actor_id": "nine", "actions": {}},
            {"id": "b2", "t_start": 2.0, "t_end": 4.0, "actor_id": "ferrum", "actions": {}},
        ],
        cast=[
            {"id": "nine", "rig_ref": "skull_mk3", "setup_id": "a", "facing": "right"},
            {"id": "ferrum", "rig_ref": "adept_v3", "setup_id": "b", "facing": "left"},
        ],
    )
    assert active_setup(sc, 1.0).id == "a"
    assert active_setup(sc, 3.0).id == "b"
    assert active_setup(sc, 99.0).id == "a"  # no beat: scene.setups[0]


def test_active_setup_none_without_setups():
    sc = _scene([], cast=[{"id": "n", "rig_ref": "skull_mk3", "setup_id": "x", "facing": "right"}])
    assert active_setup(sc, 0.0) is None


def test_hfov_default_unchanged_and_lens_aware():
    assert math.isclose(hfov_deg(), math.degrees(2 * math.atan(36 / (2 * FOCAL_MM))))
    assert math.isclose(hfov_deg(100.0), math.degrees(2 * math.atan(36 / 200)))


def test_project_defaults_match_old_formula():
    pos = (0.0, STUB_Y, 1.35)
    basis = camera_basis(pos, (90, 0, 0))
    x, y = project((0.0, 0.0, 1.35), pos, basis, 1920, 1080)
    assert (x, y) == pytest.approx((960.0, 540.0))


def test_project_lens_and_shift():
    pos = (0.0, -8.0, 1.35)
    basis = camera_basis(pos, (90, 0, 0))
    # 1 m right at 8 m depth, 100 mm lens: f = 100/36*1920 px.
    x, y = project((1.0, 0.0, 1.35), pos, basis, 1920, 1080, lens_mm=100.0)
    assert x == pytest.approx(960 + 100 / 36 * 1920 / 8)
    # +shift_x moves the window right, so the image moves left by shift*W.
    x2, y2 = project((1.0, 0.0, 1.35), pos, basis, 1920, 1080, lens_mm=100.0, shift=(0.5, 0.25))
    assert x2 == pytest.approx(x - 960)
    assert y2 == pytest.approx(y + 0.25 * 1920)


def test_actor_boxes_use_scene_optics():
    base = _scene([_setup("a")])
    zoom = _scene([_setup("a", camera_lens_mm=100.0)])
    b0 = actor_boxes(base, 1920, 1080)[0]
    b1 = actor_boxes(zoom, 1920, 1080)[0]
    w0, w1 = b0.x1 - b0.x0, b1.x1 - b1.x0
    assert w1 == pytest.approx(2 * w0)
