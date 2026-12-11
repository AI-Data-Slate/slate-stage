"""Parsing and word-to-turn assignment for cues.json v1."""

from __future__ import annotations

import json
from pathlib import Path


def load_timings(path: Path | str) -> list[dict]:
    """Load a scene timings.json (a list of turn dicts)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("timings.json must be a list of turns")
    return data


def load_words(path: Path | str) -> dict:
    """Load a faster-whisper words.json: {model, wav, wav_sha256, words: [[w,t0,t1],...]}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("words"), list):
        raise ValueError("words.json must be an object with a 'words' list")
    return data


def assign_words(
    words_data: dict, turns: list[dict], unassigned: str = "ignore"
) -> list[dict]:
    """Assign each word to the turn containing its midpoint.

    Returns [{t0, t1, w, turn}] with absolute scene times. Word times in
    words.json are already scene-absolute (faster-whisper over the whole scene).
    """
    result: list[dict] = []
    for word in words_data["words"]:
        w, t0, t1 = word[0], float(word[1]), float(word[2])
        midpoint = (t0 + t1) / 2.0
        turn_i = None
        for turn in turns:
            if turn["start_s"] <= midpoint <= turn["end_s"]:
                turn_i = turn["i"]
                break
        if turn_i is None and unassigned == "nearest":
            # Whisper word spans can straddle a turn's audible gap (e.g. EP09
            # word 'Read' at 54.16-55.16 falls between turns ending 54.319
            # and starting 54.927). Assign to the nearest turn by boundary.
            nearest = min(
                turns,
                key=lambda t: min(abs(midpoint - t["start_s"]), abs(midpoint - t["end_s"])),
            )
            turn_i = nearest["i"]
        if turn_i is None:
            if unassigned == "raise":
                raise ValueError(f"No turn contains word midpoint {midpoint}: {w!r}")
            continue
        result.append({"t0": t0, "t1": t1, "w": w, "turn": turn_i})
    return result
