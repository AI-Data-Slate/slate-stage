"""Semantic validation tests for shot-transition contracts and continuity."""

from __future__ import annotations

from pathlib import Path

from slate_stage.schema import Scene
from slate_stage.validate import load_scene, main, validate_semantics

REPO = Path(__file__).resolve().parents[1]


def _scene_dict(**overrides):
    base = {
        "meta": {"fps": 24, "resolution": [1920, 1080], "aspect": "16:9"},
        "cast": [
            {"id": "nine", "rig_ref": "skull_mk3", "setup_id": "front", "facing": "right"},
            {"id": "ferrum", "rig_ref": "adept_v3", "setup_id": "front", "facing": "left"},
        ],
        "setups": [
            {
                "id": "front",
                "set_ref": "r",
                "camera_pos": [0.0, -8.0, 1.35],
                "camera_rotation": [90.0, 0.0, 0.0],
                "cast_marks": {
                    "nine": {"position": [-1.0, 0.0, 1.35], "scale": 1.0},
                    "ferrum": {"position": [1.0, 0.0, 1.35], "scale": 1.0},
                },
            },
            {
                "id": "flipped",
                "set_ref": "r",
                "camera_pos": [0.0, -8.0, 1.35],
                "camera_rotation": [90.0, 0.0, 0.0],
                "cast_marks": {
                    "nine": {"position": [1.0, 0.0, 1.35], "scale": 1.0},
                    "ferrum": {"position": [-1.0, 0.0, 1.35], "scale": 1.0},
                },
            },
        ],
        "beats": [
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 2.0,
                "actor_id": "nine",
                "setup_id": "front",
                "actions": {},
            },
            {
                "id": "b2",
                "t_start": 2.0,
                "t_end": 4.0,
                "actor_id": "ferrum",
                "setup_id": "front",
                "actions": {},
            },
        ],
        "camera_moves": [],
        "audio": {"stems": [], "cues_ref": "missing_cues.json"},
    }
    base.update(overrides)
    return base


def test_existing_scenes_pass_validation():
    for name in ("sample.yaml", "ep09_s02.yaml", "ep09_s02_excerpt.yaml"):
        path = REPO / "scenes" / name
        scene, errors = load_scene(path)
        assert errors == [], f"{name}: {errors}"
        assert scene is not None
        sem = validate_semantics(scene, path)
        assert sem == [], f"{name}: {sem}"


def test_duplicate_beat_id_rejected(tmp_path):
    data = _scene_dict(
        beats=[
            {"id": "dup", "t_start": 0.0, "t_end": 1.0, "actor_id": "nine", "actions": {}},
            {"id": "dup", "t_start": 1.0, "t_end": 2.0, "actor_id": "ferrum", "actions": {}},
        ]
    )
    scene = Scene.model_validate(data)
    errs = validate_semantics(scene, tmp_path / "scene.yaml")
    assert any("Duplicate beat id 'dup'" in e for e in errs)


def test_one_frame_beat_rejected(tmp_path):
    data = _scene_dict(
        beats=[
            {"id": "flash", "t_start": 0.0, "t_end": 0.03, "actor_id": "nine", "actions": {}},
        ]
    )
    scene = Scene.model_validate(data)
    errs = validate_semantics(scene, tmp_path / "scene.yaml")
    assert any("shorter than 2 frames" in e for e in errs)


def test_hard_cut_inside_camera_move_rejected(tmp_path):
    data = _scene_dict(
        camera_moves=[
            {
                "id": "m1",
                "setup_id": "front",
                "target_setup_id": "flipped",
                "t_start": 1.0,
                "t_end": 3.0,
            }
        ],
        beats=[
            {"id": "b1", "t_start": 0.0, "t_end": 2.0, "actor_id": "nine", "actions": {}},
            {
                "id": "b2",
                "t_start": 2.0,
                "t_end": 4.0,
                "actor_id": "ferrum",
                "actions": {},
                "transition": {"cut_type": "hard_cut"},
            },
        ],
    )
    scene = Scene.model_validate(data)
    errs = validate_semantics(scene, tmp_path / "scene.yaml")
    assert any("inside an active camera_move" in e for e in errs)

    # Switching cut_type to camera_move clears the error
    data["beats"][1]["transition"]["cut_type"] = "camera_move"
    scene_ok = Scene.model_validate(data)
    assert validate_semantics(scene_ok, tmp_path / "scene.yaml") == []


def test_unknown_entry_pose_rejected(tmp_path):
    data = _scene_dict(
        beats=[
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 2.0,
                "actor_id": "ferrum",
                "actions": {"pose": "smug"},
                "transition": {"cut_type": "hold", "entry_pose": "nonexistent_pose"},
            }
        ]
    )
    scene = Scene.model_validate(data)
    errs = validate_semantics(scene, tmp_path / "scene.yaml")
    assert any("transition.entry_pose references unknown pose" in e for e in errs)

    data["beats"][0]["transition"]["entry_pose"] = "droop"
    scene_ok = Scene.model_validate(data)
    assert validate_semantics(scene_ok, tmp_path / "scene.yaml") == []


def test_screen_axis_flip_caught_and_allow_axis_cross_opts_in(tmp_path):
    data = _scene_dict(
        beats=[
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 2.0,
                "actor_id": "nine",
                "setup_id": "front",
                "actions": {},
            },
            {
                "id": "b2",
                "t_start": 2.0,
                "t_end": 4.0,
                "actor_id": "ferrum",
                "setup_id": "flipped",
                "actions": {},
                "transition": {"cut_type": "hard_cut"},
            },
        ]
    )
    scene = Scene.model_validate(data)
    errs = validate_semantics(scene, tmp_path / "scene.yaml")
    assert any("flips screen-space L/R order" in e for e in errs)

    # Explicit opt-in passes
    data["beats"][1]["transition"]["allow_axis_cross"] = True
    scene_ok = Scene.model_validate(data)
    assert validate_semantics(scene_ok, tmp_path / "scene.yaml") == []

    # Without explicit transition:, strict_continuity=True still catches the flip
    del data["beats"][1]["transition"]
    scene_implicit = Scene.model_validate(data)
    assert validate_semantics(scene_implicit, tmp_path / "scene.yaml") == []
    strict_errs = validate_semantics(
        scene_implicit, tmp_path / "scene.yaml", strict_continuity=True
    )
    assert any("flips screen-space L/R order" in e for e in strict_errs)


def test_cli_strict_continuity_flag():
    assert main(["--strict-continuity", str(REPO / "scenes" / "sample.yaml")]) == 0


def test_validate_semantics_works_without_pillow(tmp_path, monkeypatch):
    """Blender's embedded Python installs only pydantic+PyYAML (no Pillow)."""
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)
    monkeypatch.setitem(sys.modules, "PIL.ImageStat", None)
    import slate_stage.qa.gates as gates_mod

    importlib.reload(gates_mod)
    try:
        data = _scene_dict(
            beats=[
                {
                    "id": "b1",
                    "t_start": 0.0,
                    "t_end": 2.0,
                    "actor_id": "nine",
                    "setup_id": "front",
                    "actions": {},
                },
                {
                    "id": "b2",
                    "t_start": 2.0,
                    "t_end": 4.0,
                    "actor_id": "ferrum",
                    "setup_id": "flipped",
                    "actions": {},
                    "transition": {"cut_type": "hard_cut"},
                },
            ]
        )
        scene = Scene.model_validate(data)
        errs = validate_semantics(scene, tmp_path / "scene.yaml")
        assert any("flips screen-space L/R order" in e for e in errs)
    finally:
        monkeypatch.undo()
        importlib.reload(gates_mod)


def test_match_cut_inside_camera_move_rejected(tmp_path):
    data = _scene_dict(
        camera_moves=[
            {
                "id": "m1",
                "setup_id": "front",
                "target_setup_id": "flipped",
                "t_start": 1.0,
                "t_end": 3.0,
            }
        ],
        beats=[
            {"id": "b1", "t_start": 0.0, "t_end": 2.0, "actor_id": "nine", "actions": {}},
            {
                "id": "b2",
                "t_start": 2.0,
                "t_end": 4.0,
                "actor_id": "ferrum",
                "actions": {},
                "transition": {"cut_type": "match_cut"},
            },
        ],
    )
    errs = validate_semantics(Scene.model_validate(data), tmp_path / "scene.yaml")
    assert any("inside an active camera_move" in e for e in errs)


def test_hold_or_camera_move_label_cannot_hide_a_setup_jump(tmp_path):
    for label in ("hold", "camera_move"):
        data = _scene_dict(
            beats=[
                {
                    "id": "b1",
                    "t_start": 0.0,
                    "t_end": 2.0,
                    "actor_id": "nine",
                    "setup_id": "front",
                    "actions": {},
                },
                {
                    "id": "b2",
                    "t_start": 2.0,
                    "t_end": 4.0,
                    "actor_id": "ferrum",
                    "setup_id": "flipped",
                    "actions": {},
                    "transition": {"cut_type": label},
                },
            ]
        )
        errs = validate_semantics(Scene.model_validate(data), tmp_path / "scene.yaml")
        assert any("camera jumps" in e for e in errs), (label, errs)
        assert any("flips screen-space L/R order" in e for e in errs), (label, errs)


def test_blank_entry_pose_rejected(tmp_path):
    for blank in ("", "   "):
        data = _scene_dict(
            beats=[
                {
                    "id": "b1",
                    "t_start": 0.0,
                    "t_end": 2.0,
                    "actor_id": "ferrum",
                    "actions": {},
                    "transition": {"cut_type": "hold", "entry_pose": blank},
                },
            ]
        )
        errs = validate_semantics(Scene.model_validate(data), tmp_path / "scene.yaml")
        assert any("entry_pose is blank" in e for e in errs), (blank, errs)
