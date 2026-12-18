"""TDD RED: review findings on the registry fallback path (no bpy needed)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))


def test_staged_manifest_verifies_every_file_not_only_images(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """JSON rig points are read by tickets 2/3: a bad hash must force fallback."""
    from rigs import registry

    art_dir = tmp_path / "adept_v3"
    art_dir.mkdir()
    (art_dir / "adept_full.png").write_bytes(b"image")
    (art_dir / "rig.json").write_bytes(b"CORRUPTED RIG JSON")
    monkeypatch.setattr(registry, "ART_ROOT", tmp_path)
    seen: list[str] = []
    monkeypatch.setattr(registry, "_log_fallback", seen.append)
    # load_rig_module must not matter: verification fails before it is used.
    assert registry.staged_manifest("adept_v3", tmp_path) is None


def test_staged_manifest_accepts_real_committed_fixture_art(tmp_path: Path):
    """Real verification success path, not a mocked verify()."""
    from rigs import registry

    source = WORKTREE / "assets" / "rigs" / "_test_card"
    art_dir = tmp_path / "_test_card"
    art_dir.mkdir()
    for source_file in ("card.png", "rig.json"):
        (art_dir / source_file).write_bytes((source / source_file).read_bytes())
    staged = registry.staged_manifest("_test_card", tmp_path)
    assert staged is not None
    manifest, returned_dir = staged
    assert manifest.rig_ref == "_test_card"
    assert returned_dir == art_dir


def test_build_actor_falls_back_when_pil_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Blender's bundled Python has no Pillow; a staged host must still render."""
    from rigs import registry

    source = WORKTREE / "assets" / "rigs" / "_test_card"
    art_dir = tmp_path / "_test_card"
    art_dir.mkdir()
    for source_file in ("card.png", "rig.json"):
        (art_dir / source_file).write_bytes((source / source_file).read_bytes())

    real_verify = registry.verify

    def no_pil_verify(manifest, root):
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr(registry, "verify", no_pil_verify)
    seen: list[str] = []
    monkeypatch.setattr(registry, "_log_fallback", seen.append)
    assert (
        registry.build_actor(
            "testcard",
            "_test_card",
            tmp_path,
            (0, 0, 0),
            art_root=tmp_path,
            allow_placeholder_rigs=True,
        )
        is None
    )
    assert seen
    assert real_verify is not None  # keep the real function reachable for other tests


def test_build_actor_falls_back_when_build_card_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A bpy API error in the no-module alpha-card path must not kill the render."""
    from rigs import registry

    art_dir = tmp_path / "adept_v3"
    art_dir.mkdir()
    (art_dir / "adept_full.png").write_bytes(b"image")
    (art_dir / "rig.json").write_bytes(b"{}")

    def fake_verify(manifest, root):
        return []

    monkeypatch.setattr(registry, "verify", fake_verify)
    monkeypatch.setattr(registry, "load_rig_module", lambda rig_ref: None)
    monkeypatch.setattr(
        "rigs.cards.build_card",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("bpy exploded")),
    )
    seen: list[str] = []
    monkeypatch.setattr(registry, "_log_fallback", seen.append)
    assert (
        registry.build_actor(
            "ferrum",
            "adept_v3",
            tmp_path,
            (0, 0, 0),
            art_root=tmp_path,
            allow_placeholder_rigs=True,
        )
        is None
    )
    assert seen


def test_build_actor_falls_back_when_rig_root_property_assignment_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Errors after module.build (location / custom props) are swallowed too."""
    from rigs import registry

    source = WORKTREE / "assets" / "rigs" / "_test_card"
    art_dir = tmp_path / "_test_card"
    art_dir.mkdir()
    for source_file in ("card.png", "rig.json"):
        (art_dir / source_file).write_bytes((source / source_file).read_bytes())

    class BrokenRoot:
        @property
        def location(self):
            raise RuntimeError("bpy exploded")

    module = importlib.import_module("rigs._test_card")
    monkeypatch.setattr(module, "build", lambda *args, **kwargs: BrokenRoot())
    monkeypatch.setattr(registry, "load_rig_module", lambda rig_ref: module)
    seen: list[str] = []
    monkeypatch.setattr(registry, "_log_fallback", seen.append)
    assert (
        registry.build_actor(
            "testcard",
            "_test_card",
            tmp_path,
            (0, 0, 0),
            art_root=tmp_path,
            allow_placeholder_rigs=True,
        )
        is None
    )
    assert seen
