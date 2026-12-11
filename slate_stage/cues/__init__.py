"""Pure-Python builders for cues.json v1 (no Blender, no subprocess, stdlib only).

All times are scene-audio seconds unless explicitly named otherwise.
Times in `turns` (speech_start_s/speech_end_s) are ABSOLUTE scene seconds;
source timings store them relative to the turn.
"""

from __future__ import annotations

from .builder import build_cues, infer_duration
from .envelope import envelope, measure_lead
from .io import assign_words, load_timings, load_words
from .merge import absolute_turns, merge_rhubarb
from .validate import validate_cues

__all__ = [
    "absolute_turns",
    "assign_words",
    "build_cues",
    "envelope",
    "infer_duration",
    "load_timings",
    "load_words",
    "measure_lead",
    "merge_rhubarb",
    "validate_cues",
]
