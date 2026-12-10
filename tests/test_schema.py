"""Tests for scene schema validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from slate_stage.schema import Aspect, Scene


def test_sample_scene_parses(sample_yaml):
    scene = Scene.model_validate(sample_yaml)
    assert scene.meta.fps == 24
    assert scene.meta.aspect == Aspect.LANDSCAPE_16_9
    assert len(scene.cast) == 2
    assert len(scene.beats) == 3


def test_invalid_aspect(sample_yaml):
    sample_yaml["meta"]["aspect"] = "4:3"
    with pytest.raises(ValidationError, match="aspect"):
        Scene.model_validate(sample_yaml)


def test_mirrored_asymmetric_rig_fails(sample_yaml):
    sample_yaml["cast"][0]["mirror"] = True
    with pytest.raises(ValidationError, match="Cannot mirror"):
        Scene.model_validate(sample_yaml)


def test_mirrored_symmetric_rig_ok(sample_yaml):
    sample_yaml["cast"][0]["rig_ref"] = "symmetric_placeholder"
    sample_yaml["cast"][0]["mirror"] = True
    scene = Scene.model_validate(sample_yaml)
    assert scene.cast[0].mirror is True


def test_beat_with_no_duration_fails(sample_yaml):
    sample_yaml["beats"][0]["t_end"] = sample_yaml["beats"][0]["t_start"]
    with pytest.raises(ValidationError, match="t_end must be"):
        Scene.model_validate(sample_yaml)


def test_duplicate_cast_ids_fail(sample_yaml):
    sample_yaml["cast"][1]["id"] = sample_yaml["cast"][0]["id"]
    with pytest.raises(ValidationError, match="unique ids"):
        Scene.model_validate(sample_yaml)
