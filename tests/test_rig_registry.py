"""TDD RED: registry resolution and fallback behavior, without importing bpy."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))


def test_registry_module_map_is_lazy_and_known_rigs_are_mapped():
    from rigs import registry

    assert registry.MODULE_BY_RIG["adept_v3"] == "rigs.ferrum"
    assert registry.MODULE_BY_RIG["skull_mk3"] == "rigs.nine"
    assert registry.MODULE_BY_RIG["_test_card"] == "rigs._test_card"
    # Unknown refs never resolve to a module.
    assert registry.module_name_for("does_not_exist") is None


def test_load_rig_module_imports_fixture_module_when_bpy_absent():
    from rigs import registry

    module = registry.load_rig_module("_test_card")
    assert module is not None
    assert module.CHANNELS == ("grille",)
    assert callable(module.build)
    assert callable(module.bake)


def test_build_actor_falls_back_without_raising_when_art_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from rigs import registry

    monkeypatch.setattr(registry, "ART_ROOT", tmp_path / "no-art")
    messages: list[str] = []
    monkeypatch.setattr(registry, "_log_fallback", lambda message: messages.append(message))
    with pytest.raises(RuntimeError, match="testcard.*staged art"):
        registry.build_actor("testcard", "_test_card", tmp_path, (0, 0, 0))
    assert not messages
    result = registry.build_actor(
        "testcard",
        "_test_card",
        tmp_path,
        allow_placeholder_rigs=True,
        position=(-2.0, 0.0, 0.0),
        art_root=tmp_path / "no-art",
    )
    assert result is None
    assert len(messages) == 1
    assert "staged art" in messages[0]


def test_build_actor_falls_back_for_unknown_rig_ref(monkeypatch: pytest.MonkeyPatch):
    from rigs import registry

    seen: list[str] = []
    monkeypatch.setattr(registry, "_log_fallback", seen.append)
    assert (
        registry.build_actor(
            "nobody", "not_a_rig", Path("."), (0, 0, 0), allow_placeholder_rigs=True
        )
        is None
    )
    assert len(seen) == 1


def test_facing_never_mirrors_even_when_scene_says_otherwise():
    from rigs import registry

    assert registry.mirror_allowed("adept_v3") is False
    assert registry.mirror_allowed("skull_mk3") is False


def test_staged_art_without_rig_module_builds_one_alpha_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Ticket 2/3 rig modules not landed yet: show the approved cut-out as a card."""
    from rigs import registry

    art_dir = tmp_path / "adept_v3"
    art_dir.mkdir()
    (art_dir / "adept_full.png").write_bytes(b"png")
    monkeypatch.setattr(registry, "verify", lambda manifest, root: [])
    monkeypatch.setattr(registry, "ART_ROOT", tmp_path)
    monkeypatch.setattr(registry, "load_rig_module", lambda rig_ref: None)
    seen: list[tuple] = []

    def fake_build_card(name, png_path, height_m, **kwargs):
        seen.append((name, png_path, height_m, kwargs))
        return {"name": name}

    import rigs.cards as cards

    monkeypatch.setattr(cards, "build_card", fake_build_card)
    with pytest.raises(RuntimeError, match="module"):
        registry.build_actor("ferrum", "adept_v3", tmp_path, (0, 0, 0))
    result = registry.build_actor(
        "ferrum",
        "adept_v3",
        tmp_path,
        position=(-2.0, 0.0, 0.0),
        art_root=tmp_path,
        allow_placeholder_rigs=True,
    )
    assert result["name"] == "Actor_ferrum"
    assert result["slate_rig"] == "adept_v3"
    assert len(seen) == 1
    assert seen[0][0] == "Actor_ferrum"
    assert seen[0][2] == pytest.approx(2.2)
