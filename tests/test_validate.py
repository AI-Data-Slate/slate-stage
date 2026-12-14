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


# --- cast_marks / Beat.setup_id semantics (SS-SLICE.1a) -----------------------------------


def _write(tmp_path, raw):
    path = tmp_path / "scene.yaml"
    path.write_text(_dump_yaml(raw), encoding="utf-8")
    scene, errors = load_scene(path)
    assert errors == [] and scene is not None
    return scene, path


def test_valid_cast_marks_and_beat_setup_id_pass(tmp_path, sample_yaml):
    sample_yaml["setups"][0]["cast_marks"] = {
        "nine": {"position": [0, 0, 0], "rig_variant": "r045"},
        "ferrum": {"position": [1, 0, 0], "rig_variant": "nostaff"},
    }
    sample_yaml["beats"][1]["setup_id"] = "left_station"
    scene, path = _write(tmp_path, sample_yaml)
    assert validate_semantics(scene, path) == []


def test_cast_marks_for_an_unknown_actor_are_rejected(tmp_path, sample_yaml):
    sample_yaml["setups"][0]["cast_marks"] = {"ghost": {"position": [0, 0, 0]}}
    scene, path = _write(tmp_path, sample_yaml)
    errs = validate_semantics(scene, path)
    assert any("cast_marks" in e and "unknown actor 'ghost'" in e for e in errs)


def test_cast_mark_rig_variant_must_exist_in_the_manifest(tmp_path, sample_yaml):
    sample_yaml["setups"][0]["cast_marks"] = {
        "ferrum": {"position": [0, 0, 0], "rig_variant": "bogus"}
    }
    scene, path = _write(tmp_path, sample_yaml)
    errs = validate_semantics(scene, path)
    assert any("cast_marks" in e and "bogus" in e and "known variants" in e for e in errs)


def test_beat_setup_id_must_name_a_setup(tmp_path, sample_yaml):
    sample_yaml["beats"][0]["setup_id"] = "nowhere"
    scene, path = _write(tmp_path, sample_yaml)
    errs = validate_semantics(scene, path)
    assert any("Beat" in e and "unknown setup 'nowhere'" in e for e in errs)
