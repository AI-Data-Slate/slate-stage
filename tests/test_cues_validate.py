"""Tests for the hand-written cues validator and validate._read_audio_end compatibility."""

from __future__ import annotations

import json

import yaml

from slate_stage.cues import validate_cues
from slate_stage.validate import load_scene, validate_semantics


def _valid_cues():
    return {
        "version": 1,
        "fps": 24,
        "lead_s": 0.35,
        "duration": 10.0,
        "source": {
            "wav": "scene.wav",
            "wav_sha256": "0" * 64,
            "timings": "scene.timings.json",
            "words": "scene.words.json",
        },
        "cast_map": {"DRONE": "nine", "ADEPT": "ferrum"},
        "turns": [
            {
                "i": 0,
                "speaker": "DRONE",
                "actor": "nine",
                "start_s": 0.0,
                "end_s": 2.0,
                "speech_start_s": 0.0,
                "speech_end_s": 1.8,
                "text": "hi",
            }
        ],
        "words": [{"t0": 0.1, "t1": 0.4, "w": "hi", "turn": 0}],
        "visemes": [{"actor": "nine", "t0": 0.0, "t1": 0.2, "shape": "A"}],
        "envelope": {"rate": 100, "nine": [0.1] * 200, "ferrum": [0.0] * 200},
    }


def test_validator_accepts_valid_cues():
    assert validate_cues(_valid_cues()) == []


def test_validator_rejects_bad_shape_and_version():
    cues = _valid_cues()
    cues["version"] = 2
    cues["visemes"][0]["shape"] = "Z"
    errors = validate_cues(cues)
    assert any("version" in e for e in errors)
    assert any("shape" in e for e in errors)


def test_validator_rejects_missing_keys():
    cues = _valid_cues()
    del cues["envelope"]
    del cues["words"]
    errors = validate_cues(cues)
    assert any("words must be a list" in e for e in errors)
    assert any("envelope" in e for e in errors)


def test_read_audio_end_with_cues_v1(tmp_path, sample_yaml):
    sample_yaml["beats"][-1]["t_end"] = 12.0
    scene_path = tmp_path / "scene.yaml"
    scene_path.write_text(yaml.safe_dump(sample_yaml, sort_keys=False), encoding="utf-8")
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "cues.json").write_text(json.dumps(_valid_cues()), encoding="utf-8")
    scene, errors = load_scene(scene_path)
    assert errors == []
    assert scene is not None
    errs = validate_semantics(scene, scene_path)
    assert any("past audio end" in e for e in errs)
