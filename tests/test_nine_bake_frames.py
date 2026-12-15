"""RED regression: Nine's bake keys video frames at render frame = vf-start+1.

This catches the double-offset bug that put every key outside the rendered
window when cues.lead_s shifts the performance frame index.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))


def test_nine_bake_maps_absolute_video_frames_to_render_range(monkeypatch):
    from rigs import nine

    calls: list[tuple[str, int]] = []

    class FakeBone:
        rotation_euler = type("Euler", (), {"z": 0.0})()

        def keyframe_insert(self, data_path, frame):
            calls.append((f"bone:{data_path}", frame))

    class FakePose:
        bones = {"jaw": FakeBone()}

    class FakeArm:
        pose = FakePose()

    class FakeRoot:
        animation_data = None

        def __init__(self):
            self.location = type("Loc", (), {"z": 0.0})()
            self.rotation_euler = type("Rot", (), {"z": 0.0})()
            self.scale = (1.0, 1.0, 1.0)

        def get(self, key, default=None):
            return {
                "nine_rig": {"gain": 8.0},
                "nine_parts": {"armature": "arm", "jaw": "jaw", "scroll": "scroll"},
            }.get(key, default)

        def keyframe_insert(self, data_path, frame):
            calls.append((f"root:{data_path}", frame))

    monkeypatch.setattr(nine, "HAS_BPY", True)
    fake_objects = {"arm": FakeArm(), "jaw": None, "scroll": None}

    class FakeData:
        objects = fake_objects

    monkeypatch.setattr(nine, "bpy", type("Bpy", (), {"data": FakeData()})())
    root = FakeRoot()
    plan = {"jaw": [(20, 0.0), (21, 0.5), (27, 1.0)]}
    nine.bake(root, plan, start_frame=20)

    render_frames = {frame for _, frame in calls}
    assert render_frames == {1, 2, 8}
    assert min(render_frames) >= 1
    assert max(render_frames) <= 8


def test_nine_bake_preserves_mark_scale_and_position(monkeypatch):
    from rigs import nine

    props = {
        "nine_rig": {"gain": 8.0, "height_m": 1.8, "hover_fit": 1.729897},
        "nine_parts": {"armature": "", "scroll": ""},
    }

    class Root:
        animation_data = None

        def __init__(self):
            self.location = type("Loc", (), {"z": 2.5})()
            self.rotation_euler = type("Rot", (), {"y": 0.0})()
            self.scale = (0.4, 0.4, 0.4)
            self.keys: list[tuple[str, int, tuple]] = []

        def get(self, key, default=None):
            return props.get(key, default)

        def __setitem__(self, key, value):
            props[key] = value

        def keyframe_insert(self, data_path, frame):
            if data_path == "scale":
                self.keys.append((data_path, frame, tuple(self.scale)))

    class FakeData:
        objects = type(
            "Objs", (), {"get": lambda self, k, d=None: None, "values": lambda self: []}
        )()

    monkeypatch.setattr(nine, "HAS_BPY", True)
    monkeypatch.setattr(nine, "bpy", type("Bpy", (), {"data": FakeData()})())
    root = Root()
    plan = {"push": [(0, 1.0)], "hover": [(0, 0.25)]}
    nine.bake(root, plan, start_frame=0)
    sx = root.keys[0][2]
    expected = nine.scale_from_push(1.0)
    assert sx == pytest.approx(tuple(0.4 * e for e in expected))
    # hover is normalized (+/-0.5 at the clamp): it maps to a small fraction of
    # the PLACED height (h/28 at the clamp), never raw metres.
    # Amplitude uses the NOMINAL height (card / hover_fit); the actor is not shrunk.
    nominal_h = 1.8 * 0.4 / 1.729897
    assert root.location.z == pytest.approx(2.5 + 0.25 * 2.0 * nominal_h / 28.0)
    # both clamp signs reach exactly +/- nominal_h/28 (stage.py k.h/28 peak)
    for sign in (1.0, -1.0):
        props.pop("nine_base_z", None)
        root.location.z = 2.5
        nine.bake(root, {"push": [(0, 1.0)], "hover": [(0, 0.5 * sign)]}, start_frame=0)
        assert root.location.z - 2.5 == pytest.approx(sign * nominal_h / 28.0)
    nine.bake(root, plan, start_frame=0)
    assert root.keys[-1][2] == pytest.approx(sx)
    assert props["nine_base_scale"] == (0.4, 0.4, 0.4)


def test_with_history_prepends_only_that_actors_pre_window_frames():
    from rigs import nine, poses

    plan = {"push": [(10, 1.05), (11, 1.05)]}
    hist = {
        ("nine", "push"): [(8, 1.0), (9, 1.0)],
        ("nine", "hover"): [(8, 0.0)],
        ("ferrum", "grille"): [(8, 0.3)],
    }
    merged = poses.with_history(plan, hist, "nine")
    assert merged["push"] == [(8, 1.0), (9, 1.0), (10, 1.05), (11, 1.05)]
    assert merged["hover"] == [(8, 0.0)] and "grille" not in merged
    assert plan == {"push": [(10, 1.05), (11, 1.05)]}  # input untouched
    assert poses.HISTORY_FRAMES >= nine.BAKE_HISTORY_FRAMES


def test_eased_pose_is_identical_with_and_without_window_boundary():
    """Pose at video frame 44 is the same whether the render starts at 40 or 44."""
    from rigs.nine import BAKE_HISTORY_FRAMES, pose_for_frame

    full = {
        "hover": [(f, -0.2 if f < 42 else -0.47) for f in range(30, 80)],
        "push": [(f, 1.0 if f < 42 else 1.05) for f in range(30, 80)],
    }
    ref = pose_for_frame(full, 40, 5)  # video frame 44, window starts at 40
    lo = 44 - BAKE_HISTORY_FRAMES
    hist = {k: [kv for kv in v if kv[0] >= lo] for k, v in full.items()}
    assert pose_for_frame(hist, 44, 1) == ref
