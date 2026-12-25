"""squig benchmark lane: batch.py takes the macOS Blender + VideoToolbox path (no real render)."""

from __future__ import annotations

from pathlib import Path

from bench import batch


def test_squig_eevee_full_renders_then_encodes_with_videotoolbox(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch.subprocess, "run", lambda argv, check: calls.append(argv))
    frames = tmp_path / "bench" / "out" / "squig" / "eevee_full"
    frames.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)  # batch.run chdirs into the frame directory; restore afterwards

    batch.run("squig", ["eevee_full"])

    render, encode, sheet = calls
    assert render[0] == str(Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    assert render[render.index("--host") + 1] == "squig"
    assert "h264_videotoolbox" in encode
    assert encode[-1] == "squig.mp4"
    assert sheet[-1] == "squig.png"
    assert Path.cwd() == frames
