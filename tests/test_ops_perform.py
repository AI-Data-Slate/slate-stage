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
    assert plan[("ferrum", "grille")] == [(start, 0.4)]


def test_load_performance_rejects_bad_version(tmp_path, ops):
    bad = tmp_path / "performance.json"
    bad.write_text('{"version": 9, "fps": 24, "actors": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        ops.load_performance(bad)


def test_load_performance_rejects_boolean_version(tmp_path, ops):
    """JSON true == 1 in Python but is not a valid v1 version marker."""
    bad = tmp_path / "performance.json"
    bad.write_text('{"version": true, "fps": 24, "actors": {}}', encoding="utf-8")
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
    """Step curve: last key at or before the frame wins; no interpolation."""
    keys = [(3, 0.0), (7, 1.0), (11, 0.0)]
    assert ops.channel_value_at(keys, 1) == 0.0  # before first key
    assert ops.channel_value_at(keys, 5) == 0.0  # held, not 0.5
    assert ops.channel_value_at(keys, 7) == 1.0
    assert ops.channel_value_at(keys, 10) == 1.0
    assert ops.channel_value_at(keys, 20) == 0.0  # after last key
    assert ops.channel_value_at(keys, 1, rest=1.0) == 1.0  # channel-specific rest


def test_channel_rest_uses_channel_specs(ops):
    assert ops.channel_rest("nine", "push") == 1.0
    assert ops.channel_rest("ferrum", "monocle_iris") == 0.7
    assert ops.channel_rest("nine", "jaw") == 0.0
    assert ops.channel_rest("unknown", "jaw") == 0.0


def test_step_curve_lookup_is_bisect_only(ops):
    keys = [(i, float(i)) for i in range(1000)]
    curve = ops.StepCurve.from_keys(keys)
    assert len(curve.frames) == 1000
    for _ in range(100000):  # 100k lookups must not rebuild a 1000-key list
        assert curve.at(999) == 999.0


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
    assert nine["jaw"][0] == (20, 1.0)  # perf frame 20 is the window start
    assert dict(nine["jaw"])[30] == 0.0  # step hold until the next key
    assert len(nine["jaw"]) == 36  # one baked value per rendered frame
    assert nine["jaw"][-1][0] == 55
    ferrum = {c: v for (a, c), v in plan.items() if a == "ferrum"}
    assert dict(ferrum["grille"])[25] == 0.5
    assert ferrum["grille"][0] == (20, 0.0)  # held before the first key
    assert ferrum["grille"][-1] == (55, 0.5)  # held after the last key


def test_baked_ep09_plan_passes_sync_gate(ops):
    """Round-2 blocker: the baked step values, not just the source, pass sync."""
    import json

    from slate_stage.qa.sync import check_sync, validate_inputs

    root = REPO
    cues = json.loads((root / "scenes/ep09_s02/cues.json").read_text(encoding="utf-8"))
    perf = ops.load_performance(root / "scenes/ep09_s02/performance.json")
    plan = ops.build_bake_plan(perf, 0, 1691)
    baked: dict = {"version": 1, "fps": perf.fps, "actors": {}}
    for (actor, channel), values in plan.items():
        baked["actors"].setdefault(actor, {})[channel] = [
            [frame, value] for frame, value in values
        ]
    assert validate_inputs(cues, baked) is None
    result = check_sync(cues, baked)
    assert result.passed, "\n".join(result.reasons)
    nine = dict(plan[("nine", "jaw")])
    ferrum = dict(plan[("ferrum", "grille")])
    assert nine[316] == 0.0  # closed on an ADEPT line (interpolation gave 0.01277)
    assert ferrum[620] == 0.0  # at rest outside Ferrum's turn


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
    # start_frame=20 -> render frame 1 == video frame 20; video 21 -> render 2.
    assert {frame for _, frame in fake.keys} == {1, 2}
    assert fake.animation_data.action.name == "BAKE_nine"


class _TrackingObject(_FakeObject):
    """Records (data_path, frame, value) at each keyframe_insert call."""

    def __init__(self, location=(0.0, 0.0, 0.0)):
        super().__init__(location)
        self.keyed_values: list[tuple[str, int, float]] = []

    def keyframe_insert(self, data_path, frame):
        super().keyframe_insert(data_path, frame)
        if data_path.startswith('["perf_'):
            prop = data_path[len('["') : -len('"]')]
            value = float(self._data[prop])
        elif "location" in data_path:
            value = float(self.location.z)
        elif "scale" in data_path:
            value = float(self.scale.z if data_path == "scale" else self.scale.x)
        else:
            value = 0.0
        self.keyed_values.append((data_path, frame, value))


@pytest.mark.parametrize("start_frame, first_video", [(620, 620), (20, 20)])
def test_bake_keys_render_frame_one_at_start_frame(
    start_frame, first_video, tmp_path, ops, monkeypatch
):
    """RED: keys must land on render frames 1..N; frame 1 == video start_frame.

    build_bake_plan yields 0-based *video* frames start..start+N-1, but the
    director renders Blender frames 1..N. Keying at video_frame+1 puts keys
    far outside the render when --start shifts the window (defect: frozen
    proxies on ADEPT turns). The correct mapping is
    render_frame = video_frame - start_frame + 1.
    """
    monkeypatch.setattr(ops, "HAS_BPY", True)
    jaw_proxy = _TrackingObject()
    monkeypatch.setattr(
        ops, "create_proxies", lambda obj, actor_id, channels: {"jaw": jaw_proxy}
    )
    perf = tmp_path / "performance.json"
    perf.write_text("{}", encoding="utf-8")

    # Distinct value at the window's first video frame so we can verify it
    # lands on render frame 1 (step curve: held from first key onward).
    actor = _TrackingObject()
    loaded = ops.Performance(
        fps=24,
        actors={"nine": {"jaw": [(first_video, 0.75), (first_video + 5, 0.25)]}},
    )
    baked = ops.bake_performance(
        {"nine": actor}, perf, start_frame, 120, expected_fps=24, perf=loaded
    )
    assert baked == 1

    all_frames = [frame for _, frame, _ in actor.keyed_values]
    assert all_frames, "no keyframes inserted"
    assert min(all_frames) == 1
    assert max(all_frames) == 120
    assert all(1 <= frame <= 120 for frame in all_frames)

    # Render frame 1 must carry the value sampled at the window's first video
    # frame (0.75), not the channel rest (0.0).
    frame_one = [value for _, frame, value in actor.keyed_values if frame == 1]
    assert frame_one and frame_one[0] == pytest.approx(0.75)

    # The proxy's custom-prop keys must use the same render-frame mapping.
    proxy_frames = [frame for _, frame, _ in jaw_proxy.keyed_values]
    assert proxy_frames
    assert min(proxy_frames) == 1
    assert max(proxy_frames) == 120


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


def test_render_frames_sets_scene_timebase(director, monkeypatch, tmp_path):
    """GLB timing follows the scene fps, not Blender's 24-fps default."""
    scene = types.SimpleNamespace(
        render=types.SimpleNamespace(
            image_settings=types.SimpleNamespace(), fps=24, fps_base=1.0
        ),
        display=types.SimpleNamespace(
            shading=types.SimpleNamespace(
                light="", color_type="", show_shadows=True
            )
        ),
    )
    rendered: list[bool] = []
    monkeypatch.setattr(director, "HAS_BPY", True)
    fake_bpy = types.SimpleNamespace(
        context=types.SimpleNamespace(scene=scene),
        ops=types.SimpleNamespace(
            render=types.SimpleNamespace(render=lambda animation: rendered.append(animation))
        ),
    )
    monkeypatch.setattr(director, "bpy", fake_bpy, raising=False)
    director.render_frames(tmp_path, 3, fps=30, fast=True)
    assert (scene.render.fps, scene.render.fps_base) == (30, 1.0)
    assert rendered == [True]


def test_contact_sheet_window_filters_and_offsets(tmp_path):
    """--start captions only in-window beats and picks the right preview file."""
    from slate_stage.qa import contact_sheet
    from slate_stage.validate import load_scene

    scene, errors = load_scene(REPO / "scenes/ep09_s02.yaml")
    assert not errors and scene is not None
    kfs = contact_sheet.select_keyframes(scene, start_s=25.0, end_s=26.0)
    assert all(25.0 <= kf.t <= 26.0 for kf in kfs)
    assert kfs  # the window start itself is a caption

    frames = {i: tmp_path / f"preview{i:04d}.png" for i in (1, 2, 5, 120)}
    selected = contact_sheet.pick_frame(frames, 25.147, 24, start_s=25.0)
    assert selected == frames[5]  # (25.147-25)*24 = 3.5 -> round 4, +1


def test_bbox_overlay_time_offsets_with_start(tmp_path):
    """Frame 8 at --start=25 evaluates the camera at 25.292s, not 0.292s."""
    from slate_stage.qa.blocking import _frame_time

    src = tmp_path / "preview0008.png"
    assert _frame_time(src, 24, 25.0) == pytest.approx(25 + 7 / 24)


def test_director_cli_reports_input_error_status(request, tmp_path):
    """Every bad --performance input makes the Blender run exit 1."""
    director_mod = request.getfixturevalue("director")
    cues = tmp_path / "cues.json"
    cues.write_text('{"lead_s": 0.85}', encoding="utf-8")

    # Explicit but missing path.
    with pytest.raises(SystemExit) as exc:
        director_mod.resolve_bake_inputs(cues, tmp_path / "missing.json", 24)
    assert exc.value.code == 1

    # Auto-resolved absence is fine: no performance, no error.
    assert director_mod.resolve_bake_inputs(cues, None, 24) == (None, 0.0, None)

    # Existing but corrupt JSON.
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        director_mod.resolve_bake_inputs(cues, bad, 24)
    assert exc.value.code == 1

    # Boolean version must not pass as v1.
    bad.write_text('{"version": true, "fps": 24, "actors": {}}', encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        director_mod.resolve_bake_inputs(cues, bad, 24)
    assert exc.value.code == 1

    # Valid artifact whose fps disagrees with the scene.
    bad.write_text('{"version": 1, "fps": 30, "actors": {}}', encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        director_mod.resolve_bake_inputs(cues, bad, 24)
    assert exc.value.code == 1
