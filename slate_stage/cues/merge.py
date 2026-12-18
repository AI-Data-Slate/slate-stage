"""Turn conversion and Rhubarb viseme merging for cues.json v1."""

from __future__ import annotations

DEFAULT_CAST_MAP = {
    "DRONE": "nine",
    "ADEPT": "ferrum",
    "SCUM": "scum",
    "INQUISITOR": "inquisitor",
}
VISEME_SHAPES = frozenset("ABCDEFGHX")


def absolute_turns(timings: list[dict], cast_map: dict[str, str] | None = None) -> list[dict]:
    """Convert turn-relative speech_*_s fields to absolute scene-audio seconds.

    Source timings store speech_start_s/speech_end_s relative to the turn's
    start_s; cues.json v1 stores them as absolute scene seconds.
    """
    cast = cast_map or DEFAULT_CAST_MAP
    turns = []
    for i, raw in enumerate(timings):
        speaker = raw["speaker"]
        start_s = float(raw["start_s"])
        turns.append(
            {
                "i": i,
                "speaker": speaker,
                "actor": cast[speaker],
                "start_s": start_s,
                "end_s": float(raw["end_s"]),
                "speech_start_s": start_s + float(raw["speech_start_s"]),
                "speech_end_s": start_s + float(raw["speech_end_s"]),
                "text": raw["text"],
            }
        )
    return turns


def merge_rhubarb(turn: dict, rhubarb_json: dict, slice_offset_s: float) -> list[dict]:
    """Convert Rhubarb -f json mouthCues to scene-time visemes.

    Rhubarb JSON is {"mouthCues": [{start, end, value}, ...]} where start/end
    are relative to the sliced turn audio. slice_offset_s is the absolute
    scene start of that slice (usually turn['speech_start_s']).
    """
    if not isinstance(rhubarb_json, dict) or "mouthCues" not in rhubarb_json:
        raise ValueError("Rhubarb JSON must have a 'mouthCues' list")
    visemes = []
    for cue in rhubarb_json["mouthCues"]:
        shape = str(cue["value"]).upper()
        if shape not in VISEME_SHAPES:
            raise ValueError(f"Unknown Rhubarb viseme shape: {shape!r}")
        visemes.append(
            {
                "actor": turn["actor"],
                "t0": slice_offset_s + float(cue["start"]),
                "t1": slice_offset_s + float(cue["end"]),
                "shape": shape,
            }
        )
    return visemes
