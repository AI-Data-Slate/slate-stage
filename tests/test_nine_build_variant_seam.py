"""Regression: the shared registry passes variant= to every rig build()."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

import inspect  # noqa: E402

from rigs import nine  # noqa: E402
from rigs.ferrum import build as ferrum_build  # noqa: E402


def test_nine_build_accepts_registry_variant_keyword():
    params = inspect.signature(nine.build).parameters
    assert "variant" in params
    assert "variant" in inspect.signature(ferrum_build).parameters
