"""Pure helper tests for the Blender-side pose layer (no bpy needed)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

from rigs.poses import layer_plan, pose_name_at  # noqa: E402

from slate_stage.validate import load_scene  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _scene():
    scene, errors = load_scene(REPO / "scenes" / "ep09_s02.yaml")
    assert errors == []
    return scene


def test_pose_name_at_uses_emotion_alias_for_each_beat():
    scene = _scene()
    assert pose_name_at(scene, "nine", 1.0) == "alarm"       # thrilled
    assert pose_name_at(scene, "ferrum", 14.0) == "rest"     # dry
    assert pose_name_at(scene, "ferrum", 30.0) == "rest"     # calm
    assert pose_name_at(scene, "nine", 37.0) == "droop"      # sulking
    assert pose_name_at(scene, "nine", 53.0) == "rest"       # smug (not a skull mood)
    assert pose_name_at(scene, "nine", 70.0) == "rest"       # no beat at/after last


def test_layer_plan_adds_pose_offsets_and_clamps():
    # Ferrum 'smug' pins head_tilt=4, lid=0.5. A perf head_tilt of 3 must clamp
    # to 5 rather than exceed the STYLE_GUIDE limit; speech channels untouched.
    plan = {
        "head_tilt": [(10, 3.0), (11, 3.0)],
        "grille": [(10, 0.4), (11, 0.6)],
        "monocle_lid": [(10, 0.0), (11, 0.0)],
    }
    layered = layer_plan(plan, "adept_v3", "smug", 10, 2)
    assert layered["head_tilt"] == [(10, 5.0), (11, 5.0)]
    assert layered["monocle_lid"] == [(10, 0.5), (11, 0.5)]
    assert layered["grille"] == [(10, 0.4), (11, 0.6)]  # speech = additive perf only


def test_layer_plan_unknown_pose_is_rest():
    plan = {"push": [(10, 1.0)]}
    assert layer_plan(plan, "skull_mk3", "unknown", 10, 1) == {"push": [(10, 1.0)]}


def test_gltf_export_kwargs_crops_negative_frames_only_for_offset_shots():
    from rigs.poses import gltf_export_kwargs

    assert gltf_export_kwargs(0) == {"export_format": "GLB", "export_animations": True}
    offset = gltf_export_kwargs(755)
    assert offset["export_negative_frame"] == "CROP"
    assert offset["export_animations"] is True
