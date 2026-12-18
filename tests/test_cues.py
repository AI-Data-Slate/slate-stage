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
