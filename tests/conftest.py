"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def sample_yaml():
    """Load the sample scene as a raw dict for mutation in tests."""
    path = Path(__file__).parent.parent / "scenes" / "sample.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture
def sample_scene_path():
    """Path to the committed sample scene."""
    return Path(__file__).parent.parent / "scenes" / "sample.yaml"
