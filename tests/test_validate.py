"""Tests for semantic scene validation and CLI."""

from __future__ import annotations

import json

from slate_stage.validate import load_scene, main, validate_semantics


def test_sample_scene_valid(sample_scene_path):
    scene, errors = load_scene(sample_scene_path)
    assert errors == []
    assert scene is not None
    assert validate_semantics(scene, sample_scene_path) == []


def test_cli_sample_exits_zero(sample_scene_path):
    assert main([str(sample_scene_path)]) == 0


def test_unknown_actor(tmp_path, sample_yaml):
    sample_yaml["beats"][0]["actor_id"] = "ghost"
    path = tmp_path / "scene.yaml"
    path.write_text(_dump_yaml(sample_yaml), encoding="utf-8")
    scene, errors = load_scene(path)
    assert errors == []
    assert scene is not None
    errs = validate_semantics(scene, path)
    assert any("unknown actor 'ghost'" in e for e in errs)


def test_overlapping_beats(tmp_path, sample_yaml):
    # Overlap two beats belonging to the same actor (nine).
    sample_yaml["beats"][1]["actor_id"] = "nine"
    sample_yaml["beats"][1]["t_start"] = 3.5
    path = tmp_path / "scene.yaml"
    path.write_text(_dump_yaml(sample_yaml), encoding="utf-8")
    scene, errors = load_scene(path)
    assert errors == []
    assert scene is not None
    errs = validate_semantics(scene, path)
    assert any("Overlapping beats" in e for e in errs)


def test_beat_past_audio_end(tmp_path, sample_yaml):
    sample_yaml["beats"][-1]["t_end"] = 12.0
    path = tmp_path / "scene.yaml"
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "cues.json").write_text(
        json.dumps({"duration": 10.0}), encoding="utf-8"
    )
    path.write_text(_dump_yaml(sample_yaml), encoding="utf-8")
    scene, errors = load_scene(path)
    assert errors == []
    assert scene is not None
    errs = validate_semantics(scene, path)
    assert any("past audio end" in e for e in errs)


def test_mirrored_asymmetric_actor_semantic(tmp_path, sample_yaml):
    sample_yaml["cast"][0]["mirror"] = True
    # Bypass schema check by writing raw YAML; semantic check must catch it
    path = tmp_path / "scene.yaml"
    path.write_text(_dump_yaml(sample_yaml), encoding="utf-8")
    scene, errors = load_scene(path)
    # The schema will reject it, but load_scene returns errors
    assert any("Cannot mirror" in e for e in errors)


def test_broken_fixture_cli_exits_one(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("meta:\n  fps: not-a-number\n", encoding="utf-8")
    assert main([str(path)]) == 1


def _dump_yaml(data):
    import yaml

    return yaml.safe_dump(data, sort_keys=False)
