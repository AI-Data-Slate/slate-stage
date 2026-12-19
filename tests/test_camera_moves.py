"""Pure-Python tests for named camera-move trajectories."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from slate_stage import camera_moves as cm
from slate_stage.camera_program import camera_state_at, rack_focus_frames
from slate_stage.schema import Scene
from slate_stage.validate import load_scene, validate_semantics

ROOT = Path(__file__).resolve().parents[1]


def _scene(sample_yaml, kind, params, **extra):
    data = copy.deepcopy(sample_yaml)
    move = {
        "id": "m1",
        "setup_id": "left_station",
        "t_start": 2.0,
        "t_end": 6.0,
        "move_kind": kind,
        "params": params,
        **extra,
    }
    data["camera_moves"] = [move]
    return Scene.model_validate(data)


def _errors(scene):
    return validate_semantics(scene, Path("scenes/sample.yaml"))


TARGET = [0.0, 0.0, 1.5]


LEFT = (-2.0, -8.0, 1.6)  # left_station camera after the stub pull-back


def test_orbit_endpoints_and_midpoint(sample_yaml):
    # Trajectory starts exactly at the start station, so no continuity correction.
    tgt = [0.0, 0.0, 1.35]  # the stub station's own aim point
    a0 = math.degrees(math.atan2(LEFT[1] - tgt[1], LEFT[0] - tgt[0]))
    radius = math.hypot(LEFT[0] - tgt[0], LEFT[1] - tgt[1])
    p = {"target": tgt, "radius_m": radius, "angle_deg_start": a0, "angle_deg_end": a0 + 90}
    scene = _scene(sample_yaml, "orbit", p)
    start, mid, end = (camera_state_at(scene, t) for t in (2.0, 4.0, 6.0))
    assert start.position == pytest.approx(LEFT, abs=1e-9)
    a = math.radians(a0 + 45)
    assert mid.position[:2] == pytest.approx(
        (radius * math.cos(a), radius * math.sin(a)), abs=1e-9
    )
    a = math.radians(a0 + 90)
    assert end.position[:2] == pytest.approx((radius * math.cos(a), radius * math.sin(a)), abs=1e-9)
    # Always aims at the target.
    for st in (start, mid, end):
        look = cm.forward_vector(st.rotation)
        to_t = [tgt[i] - st.position[i] for i in range(3)]
        n = math.sqrt(sum(c * c for c in to_t))
        assert look == pytest.approx([c / n for c in to_t], abs=1e-9)
    assert _errors(scene) == []


def test_dolly_zoom_holds_subject_width(sample_yaml):
    p = {"target": TARGET, "lens_start_mm": 50, "lens_end_mm": 100}
    scene = _scene(sample_yaml, "dolly_zoom", p)
    widths = []
    for t in (2.0, 3.0, 4.0, 5.5, 6.0):
        st = camera_state_at(scene, t)
        dist = math.dist(st.position, TARGET)
        widths.append(dist * cm.SENSOR_MM / st.lens_mm)  # subject width at the target plane
    assert widths == pytest.approx([widths[0]] * len(widths), rel=1e-9)
    assert camera_state_at(scene, 2.0).lens_mm == pytest.approx(50)
    assert camera_state_at(scene, 6.0).lens_mm == pytest.approx(100)
    assert camera_state_at(scene, 4.0).lens_mm == pytest.approx(75)
    assert _errors(scene) == []


def test_path_hits_waypoints_and_aims(sample_yaml):
    wps = [list(LEFT), [0, -5, 2.0], [3, -6, 1.6]]
    scene = _scene(sample_yaml, "path", {"waypoints": wps, "target": TARGET})
    assert camera_state_at(scene, 2.0).position == pytest.approx(wps[0])
    assert camera_state_at(scene, 4.0).position == pytest.approx(wps[1])
    assert camera_state_at(scene, 6.0).position == pytest.approx(wps[2])
    assert _errors(scene) == []


def test_path_look_at_and_tangent_modes(sample_yaml):
    wps = [[0, -6, 1.6], [2, -6, 1.6]]
    look = [[0, 0, 1.5], [2, 0, 1.5]]
    data = copy.deepcopy(sample_yaml)  # an explicit-rotation station at the first waypoint
    data["setups"][0]["camera_pos"] = wps[0]
    data["setups"][0]["camera_rotation"] = list(cm.aim_rotation(_p(wps[0]), _p(look[0])))
    s1 = _scene(data, "path", {"waypoints": wps, "look_at": look})
    assert _errors(s1) == []
    fwd = cm.forward_vector(camera_state_at(s1, 4.0).rotation)
    assert fwd == pytest.approx((0.0, 1.0, 0.0), abs=0.05)
    data["setups"][0]["camera_rotation"] = list(cm.aim_rotation(_p(wps[0]), _p(wps[1])))
    s2 = _scene(data, "path", {"waypoints": wps})
    fwd = cm.forward_vector(camera_state_at(s2, 4.0).rotation)
    assert fwd == pytest.approx((1.0, 0.0, 0.0), abs=1e-6)


def test_rack_holds_pose_and_pulls_focus(sample_yaml):
    data = copy.deepcopy(sample_yaml)
    data["setups"][0]["camera_fstop"] = 2.8
    data["setups"][0]["camera_focus_m"] = 4.0
    data["camera_moves"] = [
        {
            "id": "r",
            "setup_id": "left_station",
            "t_start": 2.0,
            "t_end": 6.0,
            "move_kind": "rack",
            "params": {"focus_start_m": 2.0, "focus_end_m": 6.0},
        }
    ]
    scene = Scene.model_validate(data)
    assert _errors(scene) == []
    a, b, c = (camera_state_at(scene, t) for t in (2.0, 4.0, 6.0))
    assert a.focus_m == pytest.approx(2.0)
    assert b.focus_m == pytest.approx(4.0)
    assert c.focus_m == pytest.approx(6.0)
    assert a.position == b.position == c.position
    assert a.rotation == b.rotation == c.rotation
    # Focus never moves outside a rack move.
    assert camera_state_at(scene, 8.0).focus_m == pytest.approx(4.0)
    frames = rack_focus_frames(scene, 0.0, 240, 24)
    assert min(frames) == 2 * 24 + 1 and max(frames) == 6 * 24  # 6.0 s frame excluded
    assert 6 * 24 + 1 not in frames


def test_rack_requires_fstop(sample_yaml):
    scene = _scene(sample_yaml, "rack", {"focus_start_m": 2.0, "focus_end_m": 5.0})
    assert any("camera_fstop" in e for e in _errors(scene))


def test_walk_is_deterministic_bounded_and_zero_at_ends(sample_yaml):
    p = {"amplitude_m": 0.05, "rot_deg": 1.0, "freq_hz": 2.0, "seed": 7}
    scene = _scene(sample_yaml, "walk", p)
    base = _scene(sample_yaml, "walk", {"amplitude_m": 0.0, "rot_deg": 0.0})
    times = [2.0 + i * 0.25 for i in range(17)]
    run1 = [camera_state_at(scene, t) for t in times]
    run2 = [camera_state_at(scene, t) for t in times]
    assert run1 == run2
    assert run1[0].position == pytest.approx(camera_state_at(base, 2.0).position)
    assert run1[-1].position == pytest.approx(camera_state_at(base, 6.0).position)
    moved = 0
    for t, st in zip(times, run1, strict=True):
        ref = camera_state_at(base, t)
        d = [st.position[i] - ref.position[i] for i in range(3)]
        assert max(abs(x) for x in d) <= 0.05 + 1e-12
        moved += any(abs(x) > 1e-6 for x in d)
    assert moved > 8
    other = _scene(sample_yaml, "walk", {**p, "seed": 8})
    assert [camera_state_at(other, t).position for t in times] != [s.position for s in run1]
    assert _errors(scene) == []


def test_walk_default_seed_is_stable_per_move_id():
    assert cm.walk_seed("m1", {}) == cm.walk_seed("m1", {})
    assert cm.walk_seed("m1", {}) != cm.walk_seed("m2", {})
    assert cm.walk_seed("m1", {"seed": 5}) == 5


@pytest.mark.parametrize(
    ("kind", "params", "needle"),
    [
        (
            "orbit",
            {"target": TARGET, "radius_m": -1, "angle_deg_start": 0, "angle_deg_end": 9},
            "radius_m",
        ),
        (
            "orbit",
            {"target": TARGET, "radius_m": 1, "angle_deg_start": 5, "angle_deg_end": 5},
            "differ",
        ),
        ("orbit", {"target": TARGET, "radius_m": 1, "angle_deg_start": 0}, "missing param"),
        (
            "orbit",
            {"target": TARGET, "radius_m": 1, "angle_deg_start": 0, "angle_deg_end": 9, "bogus": 1},
            "unknown param",
        ),
        (
            "orbit",
            {"target": [0, 0], "radius_m": 1, "angle_deg_start": 0, "angle_deg_end": 9},
            "target",
        ),
        ("dolly_zoom", {"target": TARGET, "lens_start_mm": 0, "lens_end_mm": 50}, "lens_start_mm"),
        ("path", {"waypoints": [[0, 0, 0]]}, "waypoints"),
        ("path", {"waypoints": [[1, 1, 1], [1, 1, 1]]}, "zero length"),
        (
            "path",
            {"waypoints": [[0, 0, 0], [1, 0, 0]], "target": TARGET, "look_at": [TARGET, TARGET]},
            "not both",
        ),
        ("path", {"waypoints": [[0, 0, 0], [1, 0, 0]], "look_at": [TARGET]}, "look_at"),
        ("rack", {"focus_start_m": 2, "focus_end_m": 2}, "differ"),
        ("rack", {"focus_start_m": -2, "focus_end_m": 3}, "focus_start_m"),
        ("walk", {"freq_hz": 0}, "freq_hz"),
        ("walk", {"amplitude_m": -0.1}, "amplitude_m"),
        ("walk", {"seed": 1.5}, "seed"),
        ("walk", {"seed": True}, "seed"),
        ("lerp", {"radius_m": 1}, "unknown param"),
    ],
)
def test_invalid_params_fail_closed(sample_yaml, kind, params, needle):
    scene = _scene(sample_yaml, kind, params, target_setup_id="right_station")
    errs = _errors(scene)
    assert any(needle in e for e in errs), errs


def test_dolly_zoom_start_on_target_rejected(sample_yaml):
    # left_station camera is at (-2, -8, 1.6) after the stub pull-back.
    p = {"target": [-2.0, -8.0, 1.6], "lens_start_mm": 50, "lens_end_mm": 70}
    assert any("coincides" in e for e in _errors(_scene(sample_yaml, "dolly_zoom", p)))


def test_schema_stays_strict(sample_yaml):
    with pytest.raises(ValidationError):
        _scene(sample_yaml, "walk", {}, surprise=1)
    with pytest.raises(ValidationError):
        _scene(sample_yaml, "spiral", {})
    with pytest.raises(ValidationError, match="params require"):
        _scene(sample_yaml, None, {"x": 1})
    schema = json.loads((ROOT / "schema" / "scene.schema.json").read_text("utf-8"))
    props = schema["properties"]["camera_moves"]["items"]["properties"]
    assert set(cm.MOVE_KINDS) <= set(props["move_kind"]["enum"])
    assert props["params"]["type"] == "object"


def test_omitted_kind_and_lerp_are_identical(sample_yaml):
    data = copy.deepcopy(sample_yaml)
    plain = Scene.model_validate(data)
    data["camera_moves"][0]["move_kind"] = "lerp"
    explicit = Scene.model_validate(data)
    for t in (0.0, 2.0, 3.3, 5.0, 8.0, 9.9):
        assert camera_state_at(plain, t) == camera_state_at(explicit, t)


def test_committed_scenes_unchanged():
    golden = json.loads((ROOT / "tests" / "fixtures" / "camera_golden.json").read_text("utf-8"))
    import gen_camera_golden

    assert gen_camera_golden.snapshot() == golden
    paths = sorted((ROOT / "scenes").glob("*.yaml"))
    loaded = [load_scene(p)[0] for p in paths]
    for scene in filter(None, loaded):
        assert all(m.move_kind is None and not m.params for m in scene.camera_moves)


def test_rig_ramps_focus_only_on_rack_frames(monkeypatch):
    import camera_rig
    from test_camera_rig_cuts import _fake_camera

    monkeypatch.setattr(camera_rig, "HAS_BPY", True)
    cam, _, data_curves = _fake_camera([1, 2, 3, 4, 5])
    camera_rig.finish_optics(cam, hard_cut_frames={4}, rack_frames={2, 3, 4})
    modes = {
        fc.data_path: {int(k.co[0]): k.interpolation for k in fc.keyframe_points}
        for fc in data_curves
    }
    assert modes["dof.focus_distance"] == {
        1: "CONSTANT",
        2: "LINEAR",
        3: "LINEAR",
        4: "CONSTANT",  # hard cut wins
        5: "CONSTANT",
    }
    assert set(modes["dof.aperture_fstop"].values()) == {"CONSTANT"}
    assert set(modes["dof.use_dof"].values()) == {"CONSTANT"}


def _p(v):
    return (float(v[0]), float(v[1]), float(v[2]))


RIGHT = (2.0, -8.0, 1.6)
WAYPOINTS = [[0, -6, 1.6], [3, -4, 2.5], [5, -7, 1.2]]
CONTINUITY_CASES = [
    ("orbit", {"target": [1, 0, 1], "radius_m": 4, "angle_deg_start": 10, "angle_deg_end": 200}),
    ("path", {"waypoints": WAYPOINTS, "target": [0, 0, 1.5]}),
    ("path", {"waypoints": WAYPOINTS}),
    ("walk", {"amplitude_m": 0.05, "rot_deg": 1.0, "seed": 3}),
    ("rack", {"focus_start_m": 2.0, "focus_end_m": 5.0}),
]


def _fstop_scene(sample_yaml, kind, params, **extra):
    data = copy.deepcopy(sample_yaml)
    data["setups"][0]["camera_fstop"] = 2.8
    data["setups"][0]["camera_focus_m"] = 4.0
    data["setups"][1]["camera_lens_mm"] = 85
    scene = _scene(data, kind, params, **extra)
    return scene


def _static(sample_yaml):
    data = copy.deepcopy(sample_yaml)
    data["camera_moves"] = []
    return Scene.model_validate(data)


def _pose_close(a, b):
    assert a.position == pytest.approx(b.position, abs=1e-6)
    # Compare look directions: Euler triples may differ by full turns.
    # A stub (all-zero) station rotation means "aim at the stub look-at point".
    fa = cm.forward_vector(cm.explicit_rotation(a.position, a.rotation))
    fb = cm.forward_vector(cm.explicit_rotation(b.position, b.rotation))
    assert fa == pytest.approx(fb, abs=1e-6)


@pytest.mark.parametrize(("kind", "params"), CONTINUITY_CASES)
def test_named_moves_start_at_start_station(sample_yaml, kind, params):
    scene = _fstop_scene(sample_yaml, kind, params)
    assert _errors(scene) == []
    ref = camera_state_at(_static(sample_yaml), 1.0)  # static left_station
    _pose_close(camera_state_at(scene, 2.0), ref)
    _pose_close(camera_state_at(scene, 2.0 - 1e-7), ref)
    # Slope is bounded: no frame-sized jump right after the start.
    nxt = camera_state_at(scene, 2.0 + 1e-6)
    assert math.dist(nxt.position, ref.position) < 1e-3


@pytest.mark.parametrize(("kind", "params"), CONTINUITY_CASES)
def test_named_moves_land_on_target_station(sample_yaml, kind, params):
    scene = _fstop_scene(sample_yaml, kind, params, target_setup_id="right_station")
    assert _errors(scene) == []
    end = camera_state_at(scene, 6.0)
    after = camera_state_at(scene, 6.0 + 1e-3)
    ref = camera_state_at(_static(sample_yaml), 7.0)  # static right_station
    assert ref.position == pytest.approx(RIGHT)
    _pose_close(end, ref)
    assert end.lens_mm == pytest.approx(85)
    assert end.shift == pytest.approx(ref.shift)
    assert math.dist(after.position, end.position) < 0.05
    # No hard camera cut is reported at either end of the move.
    from slate_stage.transitions import camera_cuts

    assert not [c for c in camera_cuts(scene) if c.t in (2.0, 6.0)]


def test_walk_with_target_has_no_yaw_pop(sample_yaml):
    scene = _scene(sample_yaml, "walk", {"seed": 1}, target_setup_id="right_station")
    before, at = camera_state_at(scene, 2.0 - 1e-6), camera_state_at(scene, 2.0)
    _pose_close(at, before)


def test_dolly_zoom_lens_and_target_setup_rules(sample_yaml):
    p = {"target": TARGET, "lens_start_mm": 35, "lens_end_mm": 70}
    errs = _errors(_scene(sample_yaml, "dolly_zoom", p))
    assert any("lens_start_mm must equal" in e for e in errs)
    p["lens_start_mm"] = 50
    scene = _scene(sample_yaml, "dolly_zoom", p, target_setup_id="right_station")
    assert any("omit target_setup_id" in e for e in _errors(scene))


def test_duplicate_move_ids_and_combined_errors(sample_yaml):
    data = copy.deepcopy(sample_yaml)
    walk = {"id": "m1", "setup_id": "left_station", "t_start": 1.0, "t_end": 2.0}
    data["camera_moves"] = [
        {**walk, "move_kind": "walk", "params": {}},
        {**walk, "move_kind": "walk", "params": {"freq_hz": 0}},
    ]
    data["beats"][1]["actor_id"] = "ghost"  # an unrelated, camera-free error
    errs = _errors(Scene.model_validate(data))
    assert any("Duplicate camera move id 'm1'" in e for e in errs)
    assert any("freq_hz" in e for e in errs)
    assert any("unknown actor 'ghost'" in e for e in errs)
