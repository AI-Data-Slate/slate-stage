"""EP09 fixture-backed tests for timings, words, visemes and the full builder."""

from __future__ import annotations

import json
from pathlib import Path

from slate_stage.cues import (
    absolute_turns,
    assign_words,
    build_cues,
    load_timings,
    load_words,
    merge_rhubarb,
    validate_cues,
)

FIXTURES = Path(__file__).parent / "fixtures" / "ep09_s02"


def test_absolute_speech_conversion_ep09():
    turns = absolute_turns(load_timings(FIXTURES / "scene_02.timings.json"))
    assert len(turns) == 9
    # Source stores speech edges relative to the turn; cues stores absolute scene seconds.
    assert turns[1]["start_s"] == 13.032
    assert turns[1]["speaker"] == "ADEPT"
    assert turns[1]["actor"] == "ferrum"
    assert abs(turns[1]["speech_start_s"] - 13.042) < 1e-6
    assert abs(turns[1]["speech_end_s"] - 13.912) < 1e-6


def test_word_assignment_ep09():
    turns = absolute_turns(load_timings(FIXTURES / "scene_02.timings.json"))
    words = assign_words(load_words(FIXTURES / "scene_02.words.json"), turns, unassigned="nearest")
    assert len(words) == 159
    assert all(0 <= w["turn"] < len(turns) for w in words)
    assert words[40]["w"] == "Never" and words[40]["turn"] == 1


def test_viseme_offsets():
    turns = absolute_turns(load_timings(FIXTURES / "scene_02.timings.json"))
    rhubarb = json.loads((FIXTURES / "rhubarb_turn1.json").read_text(encoding="utf-8"))
    visemes = merge_rhubarb(turns[1], rhubarb, turns[1]["speech_start_s"])
    assert visemes[0]["shape"] == "X"
    assert abs(visemes[0]["t0"] - turns[1]["speech_start_s"]) < 1e-6
    assert abs(visemes[1]["t0"] - (turns[1]["speech_start_s"] + 0.12)) < 1e-6
    assert all(v["actor"] == "ferrum" for v in visemes)
    assert {v["shape"] for v in visemes} == set("ABCDEX")


def test_build_cues_schema_roundtrip(tmp_path):
    # Build from fixtures with a tiny synthetic WAV; Rhubarb provided for one turn.
    import wave

    wav = tmp_path / "scene_02.wav"
    with wave.open(str(wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)
        out.writeframes(b"\x00\x00" * 2400)

    rhubarb = json.loads((FIXTURES / "rhubarb_turn1.json").read_text(encoding="utf-8"))
    cues = build_cues(
        timings_path=FIXTURES / "scene_02.timings.json",
        words_path=FIXTURES / "scene_02.words.json",
        wav_path=wav,
        rhubarb_by_turn={1: rhubarb},
        lead_s=0.0,
    )
    assert validate_cues(cues) == []
    # JSON Schema is documentation: the dict must serialize cleanly for external validation.
    encoded = json.dumps(cues)
    assert json.loads(encoded) == cues
    assert cues["version"] == 1
    assert len(cues["turns"]) == 9
    assert len(cues["words"]) == 159
    assert len(cues["visemes"]) == 7
    assert cues["duration"] == 69.404
    assert cues["envelope"]["rate"] == 100
    schema = json.loads(
        (Path(__file__).parent.parent / "schema" / "cues.schema.json").read_text(encoding="utf-8")
    )
    assert schema["properties"]["version"]["const"] == 1
