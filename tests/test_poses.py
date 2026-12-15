"""TDD tests for the pose + mood library (SS-CAST1 ticket 4)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from slate_stage.rigs.poses import (
    PoseLibrary,
    library_for_rig,
    load_library,
    resolve_pose,
)
from slate_stage.validate import load_scene, validate_semantics

REPO = Path(__file__).resolve().parents[1]


def test_load_library_accepts_committed_ferrum_yaml():
    lib = load_library(REPO / "assets" / "poses" / "ferrum.yaml")
    assert isinstance(lib, PoseLibrary)
    assert lib.rig_ref == "adept_v3"
    assert "rest" in lib.poses
    # rest pins the resting iris so a stale pose layer cannot leave it drifted.
    assert lib.poses["rest"].offsets == {"monocle_iris": 0.7}
    assert "smug" in lib.poses


def test_load_library_rejects_out_of_range_offset(tmp_path):
    path = tmp_path / "poses_bad.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "rig_ref": "adept_v3",
                "poses": {
                    "rest": {"offsets": {}},
                    "bad": {"offsets": {"head_tilt": 12.0}},
                },
                "emotion_aliases": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="clamp"):
        load_library(path)


def test_nine_library_has_skull_stage_poses():
    lib = library_for_rig("skull_mk3")
    assert lib is not None
    for name in ("rest", "speak", "hover", "perch", "alarm", "droop"):
        assert name in lib.poses
    # Nine has no staff: asking for Ferrum's mood pose is not in its library.
    assert "smug" not in lib.poses or "servo" not in str(lib.poses.get("smug"))
    assert lib.offsets("rest") == {"push": 1.0}


def test_alias_resolution_explicit_pose_wins_unknown_falls_back():
    lib = library_for_rig("adept_v3")
    assert lib is not None
    assert lib.resolve(None, "THRILLED") == "alarm"
    assert lib.resolve(None, "  calm  ") == "rest"
    assert lib.resolve(None, "a brand new emotion") == "rest"
    assert lib.resolve("SMUG", "calm") == "smug"
    assert lib.resolve("made-up-pose", "smug") == "rest"


def test_resolve_pose_uses_beat_and_rig():
    from slate_stage.schema import ActorAction, Beat

    beat = Beat(
        id="b",
        t_start=0.0,
        t_end=1.0,
        actor_id="ferrum",
        actions=ActorAction(emotion="authoritative"),
    )
    assert resolve_pose(beat, "adept_v3") == "alarm"
    beat.actions.pose = "droop"
    assert resolve_pose(beat, "adept_v3") == "droop"


def test_validator_rejects_unknown_explicit_pose(tmp_path, sample_yaml):
    sample_yaml["beats"][0]["actions"]["pose"] = "nonexistent_pose"
    path = tmp_path / "scene.yaml"
    path.write_text(yaml.safe_dump(sample_yaml, sort_keys=False), encoding="utf-8")
    scene, errors = load_scene(path)
    assert errors == []
    semantic = validate_semantics(scene, path)
    assert any("unknown pose 'nonexistent_pose'" in e for e in semantic)


def test_validator_accepts_known_pose_and_free_text_emotion(tmp_path, sample_yaml):
    sample_yaml["beats"][0]["actions"]["pose"] = "alarm"
    sample_yaml["beats"][1]["actions"]["emotion"] = "a novel emotion"
    path = tmp_path / "scene.yaml"
    path.write_text(yaml.safe_dump(sample_yaml, sort_keys=False), encoding="utf-8")
    scene, errors = load_scene(path)
    assert errors == []
    assert not any("references" in e and "pose" in e for e in validate_semantics(scene, path))
