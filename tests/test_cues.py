import pytest

from slate_stage.cues.merge import absolute_turns


@pytest.mark.parametrize("speaker,actor", [("SCUM", "scum"), ("INQUISITOR", "inquisitor")])
def test_guest_cast_defaults_and_override(speaker, actor):
    turn = {
        "speaker": speaker,
        "start_s": 0,
        "end_s": 1,
        "speech_start_s": 0,
        "speech_end_s": 1,
        "text": "Hello",
    }
    assert absolute_turns([turn])[0]["actor"] == actor
    assert absolute_turns([turn], cast_map={speaker: "guest"})[0]["actor"] == "guest"


def test_guest_speakers_flow_through_build_envelope(tmp_path):
    import struct
    import wave

    from slate_stage.cues.envelope import envelope
    from slate_stage.cues.merge import DEFAULT_CAST_MAP

    wav = tmp_path / "s.wav"
    with wave.open(str(wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(b"".join(struct.pack("<h", 3000) for _ in range(8000)))
    turns = [
        {"speaker": s, "actor": a, "start_s": 0.0, "end_s": 1.0}
        for s, a in DEFAULT_CAST_MAP.items()
    ]
    env = envelope(wav, turns, rate=100)
    assert {"nine", "ferrum", "scum", "inquisitor"} <= set(env)
    assert all(len(env[a]) == len(env["nine"]) for a in DEFAULT_CAST_MAP.values())
