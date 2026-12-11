"""Tests for envelope gating and lead measurement (stdlib wave/array only)."""

from __future__ import annotations

import math
import struct
import wave

from slate_stage.cues import envelope, measure_lead

RATE_HZ = 24000


def _write_wav(path, samples):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE_HZ)
        frames = b"".join(struct.pack("<h", int(s)) for s in samples)
        out.writeframes(frames)


def _tone(duration_s, amplitude=12000):
    n = int(RATE_HZ * duration_s)
    return [
        amplitude * math.sin(2 * math.pi * 220 * i / RATE_HZ)
        for i in range(n)
    ]


def test_envelope_zero_outside_actor_turns(tmp_path):
    wav = tmp_path / "scene.wav"
    _write_wav(wav, _tone(2.0))
    turns = [
        {
            "i": 0,
            "speaker": "DRONE",
            "actor": "nine",
            "start_s": 0.5,
            "end_s": 1.0,
            "speech_start_s": 0.5,
            "speech_end_s": 1.0,
            "text": "hello",
        }
    ]
    env = envelope(wav, turns, {"DRONE": "nine", "ADEPT": "ferrum"})
    assert env["rate"] == 100
    assert len(env["nine"]) == 200
    assert env["nine"][25] == 0.0  # 0.25 s: outside turn
    assert env["nine"][60] > 0.0  # 0.60 s: inside turn
    assert env["nine"][150] == 0.0  # 1.50 s: outside turn
    assert all(v == 0.0 for v in env["ferrum"])


def test_measure_lead_035s(tmp_path):
    scene = _tone(1.0)
    delay = int(0.35 * RATE_HZ)
    mix = [0.0] * delay + scene
    scene_wav = tmp_path / "scene.wav"
    mix_wav = tmp_path / "mix.wav"
    _write_wav(scene_wav, scene)
    _write_wav(mix_wav, mix)
    measured = measure_lead(scene_wav, mix_wav, max_lag_s=1.0, rate=100)
    assert abs(measured - 0.35) <= 0.01


def test_measure_lead_stereo_mix(tmp_path):
    scene = _tone(1.0)
    delay = int(0.40 * RATE_HZ)
    mono_mix = [0.0] * delay + scene
    scene_wav = tmp_path / "scene.wav"
    mix_wav = tmp_path / "mix_stereo.wav"
    _write_wav(scene_wav, scene)
    with wave.open(str(mix_wav), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(RATE_HZ)
        frames = b"".join(struct.pack("<hh", int(s), int(s)) for s in mono_mix)
        out.writeframes(frames)
    measured = measure_lead(scene_wav, mix_wav, max_lag_s=1.0, rate=100)
    assert abs(measured - 0.40) <= 0.01
