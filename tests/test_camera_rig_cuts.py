"""Fake-bpy tests for CONSTANT cut interpolation on camera motion and optics."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

import camera_rig  # noqa: E402


class _Key:
    def __init__(self, frame: float):
        self.co = (frame, 0.0)
        self.interpolation = "BEZIER"


class _FCurve:
    def __init__(self, data_path: str, frames: list[int]):
        self.data_path = data_path
        self.keyframe_points = [_Key(float(f)) for f in frames]


def _fake_camera(frames: list[int]):
    obj_curves = [
        _FCurve("location", frames),
        _FCurve("rotation_euler", frames),
        _FCurve("scale", frames),
    ]
    data_curves = [
        _FCurve("lens", frames),
        _FCurve("shift_x", frames),
        _FCurve("shift_y", frames),
        _FCurve("dof.use_dof", frames),
        _FCurve("dof.aperture_fstop", frames),
        _FCurve("dof.focus_distance", frames),
    ]
    cam_data = SimpleNamespace(
        animation_data=SimpleNamespace(action=SimpleNamespace(fcurves=data_curves))
    )
    cam_obj = SimpleNamespace(
        data=cam_data,
        animation_data=SimpleNamespace(action=SimpleNamespace(fcurves=obj_curves)),
    )
    return cam_obj, obj_curves, data_curves


def test_finish_optics_and_motion_mark_hard_cuts_constant(monkeypatch):
    monkeypatch.setattr(camera_rig, "HAS_BPY", True)
    cam, obj_curves, data_curves = _fake_camera([1, 2, 3, 4, 5])
    cuts = {2, 4}

    camera_rig.finish_optics(cam, hard_cut_frames=cuts)
    camera_rig.finish_camera_motion(cam, hard_cut_frames=cuts)

    # Location & rotation_euler: CONSTANT on cut frames {2, 4}, LINEAR elsewhere
    for fc in obj_curves[:2]:
        modes = {int(k.co[0]): k.interpolation for k in fc.keyframe_points}
        assert modes == {1: "LINEAR", 2: "CONSTANT", 3: "LINEAR", 4: "CONSTANT", 5: "LINEAR"}
    # Unrelated scale curve untouched
    assert all(k.interpolation == "BEZIER" for k in obj_curves[2].keyframe_points)

    # Lens & shift: CONSTANT on {2, 4}, LINEAR elsewhere
    for fc in data_curves[:3]:
        modes = {int(k.co[0]): k.interpolation for k in fc.keyframe_points}
        assert modes == {1: "LINEAR", 2: "CONSTANT", 3: "LINEAR", 4: "CONSTANT", 5: "LINEAR"}

    # DOF curves: always CONSTANT
    for fc in data_curves[3:]:
        assert all(k.interpolation == "CONSTANT" for k in fc.keyframe_points)
