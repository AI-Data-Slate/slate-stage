"""Acting map channel spec, deterministic curves and CLI."""

from __future__ import annotations

from .actors import build_performance, scene_emotions_from_scene
from .channels import CHANNEL_SPECS, NINE_JAW_SHAPES, clamp, mood_for

__all__ = [
    "CHANNEL_SPECS",
    "NINE_JAW_SHAPES",
    "build_performance",
    "clamp",
    "mood_for",
    "scene_emotions_from_scene",
]
