"""Tests that bpy imports are isolated and the director module can be imported without Blender."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_director_imports_without_bpy():
    """The director module must be importable in plain Python (no Blender)."""
    path = Path(__file__).parent.parent / "blender" / "director.py"
    spec = importlib.util.spec_from_file_location("director_stub", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    assert module.HAS_BPY is False
