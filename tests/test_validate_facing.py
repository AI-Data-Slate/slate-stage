"""TDD RED: scene validator must reject facing that contradicts a rig manifest."""

from __future__ import annotations

from pathlib import Path

import pytest

from slate_stage.schema import Scene
from slate_stage.validate import validate_semantics


def _scene(rig_ref: str, facing: str) -> Scene:
    return Scene.model_validate(
        {
            "meta": {"fps": 24, "resolution": [320, 180], "aspect": "16:9"},
            "cast": [
                {
                    "id": "test",
                    "rig_ref": rig_ref,
                    "setup_id": "s1",
                    "facing": facing,
                    "mirror": False,
                }
            ],
            "setups": [
                {
                    "id": "s1",
                    "set_ref": "table",
                    "camera_pos": [0, -4, 1],
                    "camera_rotation": [0, 0, 0],
                }
            ],
            "beats": [],
            "audio": {"stems": [], "cues_ref": "missing.json"},
        }
    )


def test_manifest_backed_rig_rejects_wrong_facing():
    errors = validate_semantics(_scene("adept_v3", "right"), Path("scene.yaml"))
    assert any("native_facing" in err or "facing" in err for err in errors)


def test_manifest_backed_rig_accepts_matching_facing():
    assert validate_semantics(_scene("adept_v3", "left"), Path("scene.yaml")) == []
    assert validate_semantics(_scene("skull_mk3", "right"), Path("scene.yaml")) == []


def test_unknown_rig_ref_keeps_legacy_mirror_rule():
    assert validate_semantics(_scene("symmetric_placeholder", "left"), Path("scene.yaml")) == []


def test_scene_with_malformed_manifest_yaml_still_validates(tmp_path: Path, monkeypatch):
    """The director's preflight must not raise on a broken manifest (one log line)."""
    from slate_stage.rigs import paths

    rigs_root = tmp_path / "rigs"
    (rigs_root / "adept_v3").mkdir(parents=True)
    (rigs_root / "adept_v3" / "manifest.yaml").write_text(
        "rig_ref: [unterminated\n", encoding="utf-8"
    )
    monkeypatch.setattr(paths, "RIGS_ROOT", rigs_root)
    assert validate_semantics(_scene("adept_v3", "left"), Path("scene.yaml")) == []


def test_scene_rejects_multi_component_rig_ref():
    with pytest.raises(Exception, match="rig_ref"):
        _scene("subdir/unknown", "left")
