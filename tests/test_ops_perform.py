"""Blender-free tests for the performance bake module and director timing.

bpy is absent in pytest; the pure helpers plus a small mock-bpy bake harness
verify frame mapping, validation, keyframe insertion and Action naming. The
real Blender path is covered by the CI blender-smoke job and the mbp preview.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def ops():
    path = REPO / "blender" / "ops_perform.py"
    spec = importlib.util.spec_from_file_location("ops_perform", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclass needs the module registered
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


@pytest.fixture(scope="module")
def director():
    path = REPO / "blender" / "director.py"
    spec = importlib.util.spec_from_file_location("director_stub", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_ops_perform_imports_without_bpy(ops):
    assert ops.HAS_BPY is False


def test_resolve_performance_next_to_cues(tmp_path, ops):
    cues = tmp_path / "cues.json"
    cues.write_text("{}", encoding="utf-8")
    perf = tmp_path / "performance.json"
    perf.write_text("{}", encoding="utf-8")
    assert ops.resolve_performance_path(None, cues) == perf
    assert ops.resolve_performance_path(None, None) is None
    assert ops.resolve_performance_path(None, tmp_path / "other" / "cues.json") is None


def test_resolve_performance_explicit_missing_is_an_error(tmp_path, ops):
    explicit = tmp_path / "custom.json"
    with pytest.raises(FileNotFoundError, match="--performance file not found"):
        ops.resolve_performance_path(explicit, tmp_path / "cues.json")
    explicit.write_text("{}", encoding="utf-8")
    assert ops.resolve_performance_path(explicit, tmp_path / "cues.json") == explicit


def test_read_lead_s(tmp_path, ops):
    cues = tmp_path / "cues.json"
    cues.write_text(json.dumps({"lead_s": 0.85}), encoding="utf-8")
    assert ops.read_lead_s(cues) == 0.85
    assert ops.read_lead_s(None) == 0.0
    assert ops.read_lead_s(tmp_path / "missing.json") == 0.0
    cues.write_text(json.dumps({"lead_s": float("nan")}), encoding="utf-8")
    with pytest.raises(ValueError, match="lead_s"):
        ops.read_lead_s(cues)


def test_scene_start_frame_matches_perform_curves(ops):
    """Render frame 1 at t=0 must sample video frame 20 for lead_s=0.85 @24fps."""
    from slate_stage.perform.curves import frame_at

    for t in (0.0, 1.5, 25.147, 60.0):
        assert ops.scene_start_frame(t, 24, 0.85) == frame_at(t, 24, 0.85)
    assert ops.scene_start_frame(0.0, 24, 0.85) == 20
    assert ops.scene_start_frame(25.147, 24, 0.85) == 624  # ADEPT turn 3 cue


def test_cue_time_bake_maps_adept_turn_to_expected_perf_frame(ops):
    """A known ADEPT beat start lands on the same frame the sync gate uses."""
    lead = 0.85
    fps = 24
    t = 13.032  # first ADEPT turn (Ferrum, "Never heard of him.")
    start = ops.scene_start_frame(t, fps, lead)
    assert start == math.floor((t + lead) * fps + 0.5)
    perf = ops.Performance(fps=fps, actors={"ferrum": {"grille": [(start, 0.4)]}})
    plan = ops.build_bake_plan(perf, start, 1)
    assert plan[("ferrum", "grille")] == [(1, 0.4)]


def test_load_performance_rejects_bad_version(tmp_path, ops):
    bad = tmp_path / "performance.json"
    bad.write_text('{"version": 9, "fps": 24, "actors": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        ops.load_performance(bad)


@pytest.mark.parametrize(
    "payload, match",
    [
        ("[]", "JSON object"),
        ('{"version":1,"fps":true,"actors":{}}', "fps"),
        ('{"version":1,"fps":24,"actors":[]}', "actors"),
        (
            '{"version":1,"fps":24,"actors":{"nine":{"jaw":[[1,"x"]]}}}',
            "malformed key",
        ),
        (
            '{"version":1,"fps":24,"actors":{"nine":{"jaw":[[1,NaN]]}}}',
            "malformed key",
        ),
        (
            '{"version":1,"fps":24,"actors":{"nine":{"jaw":[[1,1],[1,2]]}}}',
            "duplicate frames",
        ),
    ],
)
def test_load_performance_rejects_malformed(tmp_path, ops, payload, match):
    path = tmp_path / "performance.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        ops.load_performance(path)


def test_load_performance_normalises_curves(tmp_path, ops):
    data = {
        "version": 1,
        "fps": 24,
        "actors": {"nine": {"jaw": [[7, 1.0], [3, 0.5]]}},
    }
    path = tmp_path / "performance.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    perf = ops.load_performance(path)
    assert perf.fps == 24
    assert perf.actors["nine"]["jaw"] == [(3, 0.5), (7, 1.0)]


def test_channel_value_at_and_held_between_keys(ops):
    keys = [(3, 0.0), (7, 1.0), (11, 0.0)]
    assert ops.channel_value_at(keys, 1) == 0.0  # before first key
    assert ops.channel_value_at(keys, 5) == 0.5  # linear between keys
    assert ops.channel_value_at(keys, 7) == 1.0
    assert ops.channel_value_at(keys, 20) == 0.0  # after last key


def test_bake_plan_filters_frame_window(ops):
    perf = ops.Performance(
        fps=24,
        actors={
            "nine": {"jaw": [(20, 1.0), (30, 0.0), (900, 1.0)]},
            "ferrum": {"grille": [(25, 0.5)]},
        },
    )
    plan = ops.build_bake_plan(perf, start_frame=20, frame_count=36)
    nine = {c: v for (a, c), v in plan.items() if a == "nine"}
    assert nine["jaw"][0] == (1, 1.0)  # perf frame 20 -> render frame 1
    assert dict(nine["jaw"])[11] == 0.0  # perf frame 30 -> render frame 11
    assert len(nine["jaw"]) == 36  # one baked key per rendered frame
    assert all(f <= 36 for f, _ in nine["jaw"])
    ferrum = {c: v for (a, c), v in plan.items() if a == "ferrum"}
    assert dict(ferrum["grille"])[6] == 0.5  # perf frame 25 -> render frame 6
    assert ferrum["grille"][0] == (1, 0.0)  # held before the first key
    assert ferrum["grille"][-1] == (36, 0.5)  # held after the last key


def test_proxy_plan_for_known_actors(ops):
    proxies = ops.proxy_plan({"nine", "ferrum", "unknown"})
    assert proxies["nine"] == ["jaw", "push"]
    assert proxies["ferrum"] == ["grille", "head_lift"]
    assert "unknown" not in proxies


class _Vec:
    """Minimal stand-in for mathutils.Vector."""

    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


class _FakeObject:
    def __init__(self, location=(0.0, 0.0, 0.0)):
        self.location = _Vec(*location)
        self.scale = _Vec(1.0, 1.0, 1.0)
        self.keys: list[tuple[str, int]] = []
        self._data: dict[str, float] = {}
        self.animation_data = types.SimpleNamespace(action=types.SimpleNamespace(name=""))

    def __setitem__(self, key, value):
        self._data[key] = value

    def __getitem__(self, key):
        return self._data[key]

    def keyframe_insert(self, data_path, frame):
        self.keys.append((data_path, frame))


def test_bake_with_mock_bpy_inserts_keys_and_names_action(tmp_path, ops, monkeypatch):
    """Exercise the bpy keyframe path without Blender via a minimal mock."""
    fake = _FakeObject()
    monkeypatch.setattr(ops, "HAS_BPY", True)
    monkeypatch.setattr(
        ops,
        "create_proxies",
        lambda obj, actor_id, channels: {"jaw": _FakeObject(), "push": _FakeObject()},
    )
    perf = tmp_path / "performance.json"
    perf.write_text(
        json.dumps(
            {
                "version": 1,
                "fps": 24,
                "actors": {"nine": {"jaw": [[20, 1.0], [21, 0.0]]}},
            }
        ),
        encoding="utf-8",
    )
    baked = ops.bake_performance({"nine": fake}, perf, 20, 2, expected_fps=24)
    assert baked == 1
    assert fake["perf_jaw"] == 0.0
    assert any(path == '["perf_jaw"]' for path, _ in fake.keys)
    assert {frame for _, frame in fake.keys} == {1, 2}
    assert fake.animation_data.action.name == "BAKE_nine"


def test_bake_rejects_fps_mismatch(tmp_path, ops, monkeypatch):
    monkeypatch.setattr(ops, "HAS_BPY", True)
    perf = tmp_path / "performance.json"
    perf.write_text('{"version":1,"fps":30,"actors":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match="does not match scene fps 24"):
        ops.bake_performance({}, perf, 0, 1, expected_fps=24)


def test_keyframe_camera_uses_start_offset(director, monkeypatch):
    """--start must shift the camera program in lockstep with the curves."""
    seen: list[float] = []

    monkeypatch.setattr(director, "HAS_BPY", True)
    monkeypatch.setattr(
        director, "apply_camera_state", lambda cam, state: seen.append(state)
    )
    monkeypatch.setitem(
        sys.modules,
        "slate_stage.camera_program",
        types.SimpleNamespace(camera_state_at=lambda scene, t: t),
    )

    class _Cam:
        def __init__(self):
            self.keyed: list[int] = []
            self.animation_data = None

        def keyframe_insert(self, data_path, frame):
            self.keyed.append(frame)

    cam = _Cam()
    director.keyframe_camera(cam, object(), 3, 24, start_s=25.0)
    assert seen == [25.0, 25.0 + 1 / 24, 25.0 + 2 / 24]
    assert cam.keyed == [1, 1, 2, 2, 3, 3]  # location + rotation per frame
