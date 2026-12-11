"""RMS envelopes and lead measurement using only stdlib wave + array."""

from __future__ import annotations

import math
import wave
from array import array
from pathlib import Path

DEFAULT_RATE = 100


def rms_frames(path: Path | str, rate: int = DEFAULT_RATE) -> list[float]:
    """Compute mono RMS at `rate` Hz from a PCM WAV; returns values in 0..1 rounded to 3 dp.

    Multi-channel WAVs (e.g. stereo rendered mixes) are averaged per frame to mono.
    """
    with wave.open(str(path), "rb") as wav:
        nch = wav.getnchannels()
        if nch < 1:
            raise ValueError(f"Unsupported WAV channel count: {nch}")
        sampwidth = wav.getsampwidth()
        if sampwidth not in (1, 2, 4):
            raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
        frame_rate = wav.getframerate()
        pcm = wav.readframes(wav.getnframes())

    if sampwidth == 1:
        samples = array("b", pcm)
        max_val = 128.0
    elif sampwidth == 2:
        samples = array("h")
        samples.frombytes(pcm)
        max_val = 32768.0
    else:
        samples = array("i")
        samples.frombytes(pcm)
        max_val = 2147483648.0

    window = frame_rate / rate
    out: list[float] = []
    cursor = 0
    total = len(samples) // nch
    while cursor < total:
        end = min(total, int(round((len(out) + 1) * window)))
        if end <= cursor:
            break
        chunk = samples[cursor * nch : end * nch]
        if nch == 1:
            rms = math.sqrt(sum(float(s) * s for s in chunk) / len(chunk)) / max_val
        else:
            sum_sq = 0.0
            count = end - cursor
            for k in range(0, len(chunk), nch):
                mono = sum(chunk[k : k + nch]) / nch
                sum_sq += mono * mono
            rms = math.sqrt(sum_sq / count) / max_val
        out.append(round(rms, 3))
        cursor = end
    return out


def envelope(
    wav_path: Path | str,
    turns: list[dict],
    cast_map: dict[str, str] | None = None,
    rate: int = DEFAULT_RATE,
) -> dict:
    """Per-actor RMS envelope at `rate` Hz; zero outside each actor's own turns.

    Returns {"rate": rate, "<actor>": [rms, ...], ...}.
    """
    from .merge import DEFAULT_CAST_MAP

    cast = cast_map or DEFAULT_CAST_MAP
    rms = rms_frames(wav_path, rate)
    result: dict = {"rate": rate}
    for actor in sorted(set(cast.values())):
        spans = [(t["start_s"], t["end_s"]) for t in turns if t["actor"] == actor]
        result[actor] = [
            val if any(lo <= i / rate < hi for lo, hi in spans) else 0.0
            for i, val in enumerate(rms)
        ]
    return result


def measure_lead(
    scene_wav: Path | str,
    mix_wav: Path | str,
    max_lag_s: float = 1.0,
    rate: int = DEFAULT_RATE,
) -> float:
    """Measure mix lead by cross-correlating envelopes at `rate` Hz.

    Positive result means the mix audio starts later than the scene audio by
    that many seconds.
    """
    scene = rms_frames(scene_wav, rate)
    mix = rms_frames(mix_wav, rate)
    max_lag = int(round(max_lag_s * rate))
    n = len(scene)
    m = len(mix)
    best_lag = 0
    best_score = float("-inf")
    for lag in range(-max_lag, max_lag + 1):
        score = 0.0
        for i in range(n):
            j = i - lag
            if 0 <= j < m:
                score += scene[i] * mix[j]
        if score > best_score:
            best_score = score
            best_lag = lag
    # Correlation index `j = i - lag` peaks negative when `mix` is delayed
    # relative to `scene`; report the convention "mix lead = positive = mix
    # starts later".
    return round(-best_lag / rate, 4)
