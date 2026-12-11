"""TDD RED: review round-2 findings on PR #13.

1. Malformed manifest YAML must not abort the director render.
2. Scene-level rig_ref must be a safe identifier before filesystem lookup.
3. Case-equivalent staged basenames must be rejected (case-insensitive Mac volume).
4. JSON-only corruption must be caught (start from valid fixture, change one file).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

WORKTREE = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "rig_manifest"
SOURCE = FIXTURES / "source"
MANIFEST = FIXTURES / "manifest.yaml"


def _scene_raw(rig_ref: str = "adept_v3", facing: str = "left") -> dict:
    return {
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


def test_semantic_validation_skips_malformed_manifest_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A broken manifest YAML must degrade to a one-line skip, not ParserError."""
    from slate_stage.rigs import paths
    from slate_stage.validate import validate_semantics

    rigs_root = tmp_path / "rigs"
    broken = rigs_root / "adept_v3"
    broken.mkdir(parents=True)
    (broken / "manifest.yaml").write_text("rig_ref: [unterminated\n", encoding="utf-8")
    monkeypatch.setattr(paths, "RIGS_ROOT", rigs_root)

    errors = validate_semantics(
        _scene_from_raw(_scene_raw()), Path("scene.yaml")
    )
    assert errors == []


def _scene_from_raw(raw: dict):
    from slate_stage.schema import Scene

    return Scene.model_validate(raw)


def test_scene_cast_rejects_path_like_rig_ref():
    """rig_ref is a filesystem component in manifest_path: enforce identifier at schema."""
    from slate_stage.schema import Scene

    with pytest.raises(ValidationError, match="rig_ref"):
        Scene.model_validate(_scene_raw(rig_ref="subdir/unknown"))


def test_manifest_rejects_case_equivalent_staged_basenames():
    """Mac render volumes are case-insensitive: card.png and Card.png collide."""
    from slate_stage.rigs.manifest import RigManifest

    raw = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    raw["files"].append(
        {
            "path": "nested/TINY.PNG",
            "sha256": raw["files"][0]["sha256"],
            "width": 2,
            "height": 4,
        }
    )
    with pytest.raises(ValidationError, match="basename"):
        RigManifest.model_validate(raw)


def test_verify_detects_json_only_corruption(tmp_path: Path):
    """Start from valid fixture art, alter ONLY rig.json: verification must fail."""
    from slate_stage.rigs.manifest import load_manifest, verify

    manifest = load_manifest(MANIFEST)
    broken = tmp_path / "valid_then_json_broken"
    shutil.copytree(SOURCE, broken)
    assert verify(manifest, broken) == []
    (broken / "rig.json").write_text("{}", encoding="utf-8")
    errors = verify(manifest, broken)
    assert any("rig.json" in err and "sha256" in err for err in errors), errors
    assert not any("tiny.png" in err for err in errors), errors
