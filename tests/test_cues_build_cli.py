"""Unit tests for slate_stage.tools.cues_build (slicing, command builder, fallback, validation)."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import pytest

from slate_stage.cues import validate_cues
from slate_stage.cues.builder import sha256_file
from slate_stage.tools.cues_build import (
    build_rhubarb_cmd,
    outside_audible_ratio,
    run_build,
    slice_turns,
    stage_inputs,
)
from slate_stage.validate import load_scene, validate_semantics

RATE_HZ = 24000
REPO_ROOT = Path(__file__).parent.parent


def _write_mono_wav(path: Path, duration_s: float, freq: float = 220.0) -> None:
    n = int(round(RATE_HZ * duration_s))
    frames = b"".join(
        struct.pack("<h", int(10000 * math.sin(2 * math.pi * freq * i / RATE_HZ)))
        for i in range(n)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE_HZ)
        out.writeframes(frames)


def test_slice_turns_extracts_audible_spans(tmp_path):
    wav = tmp_path / "scene.wav"
    _write_mono_wav(wav, 3.0)
    turns = [
        {
            "i": 0,
            "speaker": "DRONE",
            "actor": "nine",
            "start_s": 0.0,
            "end_s": 1.2,
            "speech_start_s": 0.1,
            "speech_end_s": 1.1,
            "text": "First line.",
        },
        {
            "i": 1,
            "speaker": "ADEPT",
            "actor": "ferrum",
            "start_s": 1.5,
            "end_s": 2.8,
            "speech_start_s": 1.6,
            "speech_end_s": 2.6,
            "text": "Second line.",
        },
    ]
    work = tmp_path / "work"
    stems = slice_turns(wav, turns, work)
    assert stems == ["turn_00", "turn_01"]

    for stem, expected_text in zip(stems, ["First line.", "Second line."], strict=True):
        out_wav = work / f"{stem}.wav"
        out_txt = work / f"{stem}.txt"
        assert out_wav.is_file()
        assert out_txt.read_text(encoding="utf-8").strip() == expected_text
        with wave.open(str(out_wav), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
            assert w.getframerate() == RATE_HZ
            assert w.getnframes() == int(round(1.0 * RATE_HZ))


def test_build_rhubarb_cmd_default_and_phonetic():
    cmd = build_rhubarb_cmd(
        "/opt/bin/media-run",
        "skavenblight",
        "/repo",
        "work/ep09_scene_02",
    )
    assert cmd == [
        "/opt/bin/media-run",
        "run",
        "--target",
        "skavenblight",
        "--dir",
        "/repo",
        "--sync",
        "tools/rhubarb_turns.sh",
        "--sync",
        "work/ep09_scene_02",
        "--pull",
        "work/ep09_scene_02/rhubarb",
        "--force-pull",
        "--",
        "sh",
        "tools/rhubarb_turns.sh",
        "work/ep09_scene_02",
    ]

    cmd_fb = build_rhubarb_cmd(
        "/opt/bin/media-run",
        "skavenblight",
        "/repo",
        "work/ep09_scene_02",
        recognizer="phonetic",
        turn_stems=["turn_02", "turn_05"],
    )
    assert cmd_fb[-4:] == ["work/ep09_scene_02", "phonetic", "turn_02", "turn_05"]


def test_stage_inputs_fails_on_sha256_mismatch(tmp_path):
    pilot = tmp_path / "pilot"
    audio_dir = pilot / "audio" / "ep99"
    wav = audio_dir / "scene_01.wav"
    _write_mono_wav(wav, 1.0)
    (audio_dir / "scene_01.timings.json").write_text("[]", encoding="utf-8")
    (audio_dir / "scene_01.words.json").write_text(
        json.dumps({"wav": "scene_01.wav", "wav_sha256": "0" * 64, "words": []}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="wav_sha256 mismatch"):
        stage_inputs(pilot, "ep99", "scene_01", tmp_path / "work")


def test_outside_audible_ratio():
    visemes = [
        {"actor": "nine", "t0": 1.0, "t1": 1.2, "shape": "X"},
        {"actor": "nine", "t0": 1.2, "t1": 1.5, "shape": "B"},
        {"actor": "nine", "t0": 1.5, "t1": 2.5, "shape": "C"},  # past speech_end_s=2.0
    ]
    assert outside_audible_ratio(visemes, 1.0, 2.0) == pytest.approx(0.5)
    assert outside_audible_ratio(visemes[:2], 1.0, 2.0) == 0.0


def test_run_build_phonetic_fallback_with_mock_runner(tmp_path):
    pilot = tmp_path / "pilot"
    repo = tmp_path / "repo"
    audio_dir = pilot / "audio" / "ep99"
    wav = audio_dir / "scene_01.wav"
    _write_mono_wav(wav, 3.0)
    sha = sha256_file(wav)

    timings = [
        {
            "speaker": "DRONE",
            "text": "Hello world.",
            "start_s": 0.0,
            "end_s": 1.2,
            "speech_start_s": 0.1,
            "speech_end_s": 1.1,
        },
        {
            "speaker": "ADEPT",
            "text": "Affirmative.",
            "start_s": 1.5,
            "end_s": 2.8,
            "speech_start_s": 0.1,
            "speech_end_s": 1.1,
        },
    ]
    (audio_dir / "scene_01.timings.json").write_text(json.dumps(timings), encoding="utf-8")
    (audio_dir / "scene_01.words.json").write_text(
        json.dumps({"wav": "scene_01.wav", "wav_sha256": sha, "words": [["Hello", 0.1, 0.5]]}),
        encoding="utf-8",
    )

    calls: list[list[str]] = []

    def fake_runner(cmd: list[str], *, check: bool = True):
        assert check is True
        calls.append(cmd)
        rhubarb_dir = repo / "work" / "ep99_scene_01" / "rhubarb"
        rhubarb_dir.mkdir(parents=True, exist_ok=True)
        if "phonetic" not in cmd:
            # turn_00 clean; turn_01 has non-X viseme outside audible span (1.0s slice)
            (rhubarb_dir / "turn_00.json").write_text(
                json.dumps({"mouthCues": [{"start": 0.0, "end": 0.5, "value": "B"}]}),
                encoding="utf-8",
            )
            (rhubarb_dir / "turn_01.json").write_text(
                json.dumps({"mouthCues": [{"start": 0.0, "end": 1.5, "value": "D"}]}),
                encoding="utf-8",
            )
        else:
            # Phonetic rerun fixes turn_01
            (rhubarb_dir / "turn_01.json").write_text(
                json.dumps({"mouthCues": [{"start": 0.0, "end": 0.9, "value": "C"}]}),
                encoding="utf-8",
            )

    out_path = repo / "scenes" / "ep99_s01" / "cues.json"
    cues = run_build(
        ep="ep99",
        scene="scene_01",
        out_path=out_path,
        pilot_dir=pilot,
        repo_root=repo,
        runner=fake_runner,
    )
    assert len(calls) == 2
    assert "phonetic" not in calls[0]
    assert "phonetic" in calls[1]
    assert "turn_01" in calls[1]
    assert cues["turns"][0]["recognizer"] == "pocketSphinx"
    assert cues["turns"][1]["recognizer"] == "phonetic"
    assert validate_cues(cues) == []
    assert out_path.is_file()


def test_committed_ep09_s02_scene_and_cues_valid():
    scene_path = REPO_ROOT / "scenes" / "ep09_s02.yaml"
    cues_path = REPO_ROOT / "scenes" / "ep09_s02" / "cues.json"

    scene, errors = load_scene(scene_path)
    assert errors == []
    assert scene is not None
    assert validate_semantics(scene, scene_path) == []
    assert scene.audio.stems == []
    assert scene.audio.cues_ref == "ep09_s02/cues.json"
    assert len(scene.beats) == 9

    cues = json.loads(cues_path.read_text(encoding="utf-8"))
    assert validate_cues(cues) == []
    assert len(cues["turns"]) == 9
    assert cues["lead_s"] == pytest.approx(0.85, abs=0.02)
    # Every turn has at least one viseme inside its span
    for turn in cues["turns"]:
        turn_vis = [
            v
            for v in cues["visemes"]
            if v["actor"] == turn["actor"]
            and v["t0"] >= turn["speech_start_s"] - 1e-3
            and v["t1"] <= turn["speech_end_s"] + 1e-3
        ]
        assert len(turn_vis) > 0, f"turn {turn['i']} has no visemes"
