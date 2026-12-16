"""Hand-written validator for cues.json v1 (jsonschema is not a runtime dep)."""

from __future__ import annotations

from .envelope import DEFAULT_RATE
from .merge import VISEME_SHAPES


def _num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_cues(cues: dict) -> list[str]:
    """Check required keys/types against v1. Returns a list of error strings."""
    errors: list[str] = []
    if not isinstance(cues, dict):
        return ["cues must be an object"]

    if cues.get("version") != 1:
        errors.append("version must be 1")
    if not isinstance(cues.get("fps"), int) or isinstance(cues.get("fps"), bool):
        errors.append("fps must be an integer")
    if not _num(cues.get("lead_s")):
        errors.append("lead_s must be a number")
    if not _num(cues.get("duration")):
        errors.append("duration must be a number")

    src = cues.get("source")
    if not isinstance(src, dict):
        errors.append("source must be an object")
    else:
        for key in ("wav", "wav_sha256", "timings", "words"):
            if not isinstance(src.get(key), str):
                errors.append(f"source.{key} must be a string")

    cast = cues.get("cast_map")
    if not isinstance(cast, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in cast.items()
    ):
        errors.append("cast_map must map string speaker ids to string actor ids")
        cast = {}

    turns = cues.get("turns")
    if not isinstance(turns, list):
        errors.append("turns must be a list")
        turns = []
    need_turn = {
        "i",
        "speaker",
        "actor",
        "start_s",
        "end_s",
        "speech_start_s",
        "speech_end_s",
        "text",
    }
    for i, turn in enumerate(turns):
        if not isinstance(turn, dict) or need_turn - turn.keys():
            errors.append(f"turns[{i}] missing required fields")
            continue
        if turn["speaker"] not in cast:
            errors.append(f"turns[{i}] speaker {turn['speaker']!r} not in cast_map")
        if turn["actor"] != cast.get(turn["speaker"]):
            errors.append(f"turns[{i}] actor does not match cast_map")
        for key in ("start_s", "end_s", "speech_start_s", "speech_end_s"):
            if not _num(turn[key]) or turn[key] < 0:
                errors.append(f"turns[{i}].{key} must be a non-negative number")
        if not isinstance(turn["text"], str):
            errors.append(f"turns[{i}].text must be a string")

    words = cues.get("words")
    if not isinstance(words, list):
        errors.append("words must be a list")
        words = []
    for i, word in enumerate(words):
        if not isinstance(word, dict) or not {"t0", "t1", "w", "turn"} <= word.keys():
            errors.append(f"words[{i}] missing required fields")
            continue
        if not _num(word["t0"]) or not _num(word["t1"]):
            errors.append(f"words[{i}] t0/t1 must be numbers")
        if not isinstance(word["w"], str):
            errors.append(f"words[{i}].w must be a string")
        if not isinstance(word["turn"], int) or isinstance(word["turn"], bool):
            errors.append(f"words[{i}].turn must be an integer")

    visemes = cues.get("visemes")
    if not isinstance(visemes, list):
        errors.append("visemes must be a list")
        visemes = []
    for i, vis in enumerate(visemes):
        if not isinstance(vis, dict) or not {"actor", "t0", "t1", "shape"} <= vis.keys():
            errors.append(f"visemes[{i}] missing required fields")
            continue
        if vis["shape"] not in VISEME_SHAPES:
            errors.append(f"visemes[{i}].shape must be A-H/X, got {vis['shape']!r}")
        for key in ("t0", "t1"):
            if not _num(vis[key]):
                errors.append(f"visemes[{i}].{key} must be a number")

    env = cues.get("envelope")
    if not isinstance(env, dict) or "rate" not in env:
        errors.append("envelope must contain rate")
    else:
        if env["rate"] != DEFAULT_RATE:
            errors.append(f"envelope.rate must be {DEFAULT_RATE}, got {env['rate']!r}")
        for actor in cast.values():
            vals = env.get(actor)
            if not isinstance(vals, list) or not all(_num(v) and v >= 0 for v in vals):
                errors.append(f"envelope[{actor!r}] must be a list of non-negative numbers")
    return errors
