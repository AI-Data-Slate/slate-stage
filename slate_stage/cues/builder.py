"""High-level cues.json v1 assembly from voice-input files."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .envelope import DEFAULT_RATE, envelope, measure_lead
from .io import assign_words, load_timings, load_words
from .merge import DEFAULT_CAST_MAP, absolute_turns, merge_rhubarb

SHA256_CHUNK = 1 << 20


def sha256_file(path: Path | str) -> str:
    """SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(SHA256_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def infer_duration(turns: list[dict]) -> float:
    """Scene duration from the last turn's end time."""
    return max((t["end_s"] for t in turns), default=0.0)


def build_cues(
    *,
    timings_path: Path | str,
    words_path: Path | str,
    wav_path: Path | str,
    rhubarb_by_turn: dict[int, dict] | None = None,
    cast_map: dict[str, str] | None = None,
    lead_s: float = 0.0,
    fps: int = 24,
    rate: int = DEFAULT_RATE,
    source_timings: str | None = None,
    source_words: str | None = None,
    scene_wav_for_lead: Path | str | None = None,
    max_lag_s: float = 1.0,
) -> dict:
    """Build a cues.json v1 dict from raw voice inputs.

    `rhubarb_by_turn` maps turn index -> parsed Rhubarb JSON; when absent the
    `visemes` list is empty (the ticket-2 runner fills it per turn).
    """
    timings = load_timings(timings_path)
    words_data = load_words(words_path)
    turns = absolute_turns(timings, cast_map or DEFAULT_CAST_MAP)
    word_entries = assign_words(words_data, turns, unassigned="nearest")

    visemes: list[dict] = []
    for turn in turns:
        rhubarb = (rhubarb_by_turn or {}).get(turn["i"])
        if rhubarb:
            visemes.extend(merge_rhubarb(turn, rhubarb, turn["speech_start_s"]))

    if scene_wav_for_lead is not None:
        lead_s = measure_lead(scene_wav_for_lead, wav_path, max_lag_s=max_lag_s, rate=rate)

    env = envelope(wav_path, turns, cast_map, rate=rate)
    return {
        "version": 1,
        "fps": fps,
        "lead_s": float(lead_s),
        "duration": infer_duration(turns),
        "source": {
            "wav": Path(wav_path).name,
            "wav_sha256": sha256_file(wav_path),
            "timings": source_timings or str(timings_path),
            "words": source_words or str(words_path),
        },
        "cast_map": dict(cast_map or DEFAULT_CAST_MAP),
        "turns": turns,
        "words": word_entries,
        "visemes": visemes,
        "envelope": env,
    }
