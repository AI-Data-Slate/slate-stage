"""RED: Ferrum rig variant selection on the scene cast entry.

``rig_variant`` is optional and defaults to null; existing scenes stay valid.
The scene validator must reject an unknown variant for a rig that declares
variants, so a typo cannot silently render the wrong approved art.
"""

from __future__ import annotations

import sys
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[1]


def _scene_yaml(extra_cast_line: str = "") -> str:
    return f"""meta:
  fps: 24
  resolution: [1920, 1080]
  aspect: "16:9"
cast:
  - id: ferrum
    rig_ref: adept_v3
    setup_id: right_station
    facing: left
    mirror: false
{extra_cast_line}setups:
  - id: right_station
    set_ref: reliquary_table_right
    camera_pos: [2.0, 0.0, 1.6]
beats:
  - id: idle
    t_start: 0.0
    t_end: 1.0
    actor_id: ferrum
    actions: {{}}
audio:
  stems: []
  cues_ref: ep09_s02/cues.json
"""


def test_cast_entry_defaults_to_null_variant(tmp_path: Path):
    """No field in the scene means the approved staff variant."""
    from slate_stage.schema import CastEntry

    actor = CastEntry(id="ferrum", rig_ref="adept_v3", setup_id="right_station", facing="left")
    assert actor.rig_variant is None


def test_cast_entry_accepts_nostaff_variant(tmp_path: Path):
    """A scene can explicitly request the approved nostaff art."""
    from slate_stage.schema import CastEntry

    actor = CastEntry(
        id="ferrum",
        rig_ref="adept_v3",
        setup_id="right_station",
        facing="left",
        rig_variant="nostaff",
    )
    assert actor.rig_variant == "nostaff"


def test_scene_with_variant_validates(tmp_path: Path):
    """The whole scene still validates with the added cast field."""
    from slate_stage.validate import load_scene, validate_semantics

    path = tmp_path / "scene.yaml"
    path.write_text(_scene_yaml("    rig_variant: nostaff\n"), encoding="utf-8")
    scene, errors = load_scene(path)
    assert errors == []
    assert scene is not None
    assert scene.cast[0].rig_variant == "nostaff"
    assert validate_semantics(scene, path) == []


def test_unknown_variant_is_rejected(tmp_path: Path):
    """An unsupported variant must fail validation, not fall back silently."""
    from slate_stage.validate import load_scene, validate_semantics

    path = tmp_path / "scene.yaml"
    path.write_text(_scene_yaml("    rig_variant: pointer\n"), encoding="utf-8")
    scene, errors = load_scene(path)
    assert errors == []
    assert scene is not None
    assert any("variant" in error.lower() for error in validate_semantics(scene, path))


def test_ferrum_manifest_declares_staff_and_nostaff():
    """Both approved variants are listed by the manifest."""
    from slate_stage.rigs.manifest import load_manifest
    from slate_stage.rigs.paths import manifest_path

    manifest = load_manifest(manifest_path("adept_v3"))
    assert set(manifest.variants) == {"staff", "nostaff"}


def test_registry_accepts_variant_argument(monkeypatch):
    """build_actor can choose a variant and passes it to the rig module."""
    sys.path.insert(0, str(WORKTREE / "blender"))
    import rigs.registry as registry

    seen: dict = {}
    expected = WORKTREE

    class FakeModule:
        @staticmethod
        def build(actor_id, art_dir, manifest, variant=None):
            seen["variant"] = variant
            return None

    class FakeManifest:
        variants = {
            "staff": type("V", (), {"png": "a.png", "rig_json": "rig.json"})(),
            "nostaff": type("V", (), {"png": "b.png", "rig_json": "rig2.json"})(),
        }

    monkeypatch.setattr(registry, "load_rig_module", lambda rig_ref: FakeModule)
    monkeypatch.setattr(
        registry,
        "staged_manifest",
        lambda rig_ref, art_root=None: (FakeManifest(), Path("/tmp/art")),
    )
    import pytest

    with pytest.raises(RuntimeError, match="no root"):
        registry.build_actor("ferrum", "adept_v3", expected, (0, 0, 0), variant="nostaff")
    assert seen["variant"] == "nostaff"
