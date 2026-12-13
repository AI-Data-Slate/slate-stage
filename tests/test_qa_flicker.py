"""The flicker gate on synthetic frame series (3 Hz passes, 9 Hz fails)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from PIL import Image

from slate_stage.qa import flicker

FPS = 24.0
FRAMES = 96


def _flames(tmp_path: Path, flames=((960, 540),)) -> Path:
    path = tmp_path / "flames.json"
    path.write_text(json.dumps({"size": [1920, 1080], "flames": [list(p) for p in flames]}))
    return path


def _series(
    out: Path, hz: float, amp: float, size=(480, 270), box=(200, 95, 280, 175), n=FRAMES
) -> Path:
    """Frames of luma 100 with ``box`` modulated by ``amp`` at ``hz`` (preview%04d.png)."""
    out.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        level = round(100 * (1 + amp * math.sin(2 * math.pi * hz * i / FPS)))
        image = Image.new("RGB", size, (100, 100, 100))
        image.paste((level, level, level), box)
        image.save(out / f"preview{i + 1:04d}.png")
    return out


def test_three_hz_flicker_passes(tmp_path: Path):
    frames = _series(tmp_path / "f", hz=3.0, amp=0.08)
    result = flicker.analyze(frames, "cog_wide", FPS, _flames(tmp_path))
    assert result["passed"] is True
    assert result["peak_hz"] == pytest.approx(3.0, abs=0.3)
    assert 0.002 <= result["p2p_ratio"] <= 0.25
    assert result["frames"] == FRAMES


def test_nine_hz_flicker_fails(tmp_path: Path):
    frames = _series(tmp_path / "f", hz=9.0, amp=0.08)
    result = flicker.analyze(frames, "cog_wide", FPS, _flames(tmp_path))
    assert result["passed"] is False
    assert result["peak_hz"] == pytest.approx(9.0, abs=0.3)
    assert any("Hz" in r for r in result["reasons"])


def test_steady_light_fails_the_minimum_depth(tmp_path: Path):
    frames = _series(tmp_path / "f", hz=3.0, amp=0.0)
    result = flicker.analyze(frames, "cog_wide", FPS, _flames(tmp_path))
    assert result["passed"] is False
    assert result["p2p_ratio"] < 0.002


def test_violent_flicker_fails_the_maximum_depth(tmp_path: Path):
    frames = _series(tmp_path / "f", hz=3.0, amp=0.45)
    result = flicker.analyze(frames, "cog_wide", FPS, _flames(tmp_path))
    assert result["passed"] is False
    assert result["p2p_ratio"] > 0.25


def test_the_box_follows_the_camera_crop(tmp_path: Path):
    # cog_feed crops [250,150,1450,825]; at 480x270 the flame box 160 px around
    # (960, 540) is x 252..316, y 124..188. Modulate exactly there and nowhere else.
    frames = _series(tmp_path / "f", hz=3.0, amp=0.05, box=(252, 124, 316, 188))
    result = flicker.analyze(frames, "cog_feed", FPS, _flames(tmp_path))
    assert result["box"] == [252.0, 124.0, 316.0, 188.0]
    assert result["passed"] is True
    assert result["p2p_ratio"] == pytest.approx(0.10, abs=0.015)  # the whole box is modulated


def test_a_flame_box_outside_the_frame_is_skipped_with_exit_zero(tmp_path: Path, capsys):
    frames = _series(tmp_path / "f", hz=9.0, amp=0.08)
    flames = _flames(tmp_path, [(100, 100)])  # the cog_close crop starts at x 1290
    result = flicker.analyze(frames, "cog_close", FPS, flames)
    assert result["skipped"] is True and "passed" not in result
    code = flicker.main(
        ["--frames-dir", str(frames), "--camera", "cog_close", "--flames", str(flames), "--json"]
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out)["skipped"] is True


def test_no_flame_anchors_is_skipped(tmp_path: Path):
    frames = _series(tmp_path / "f", hz=3.0, amp=0.08)
    assert flicker.analyze(frames, "cog_wide", FPS, _flames(tmp_path, []))["skipped"] is True


def test_the_heaviest_cluster_is_chosen(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(flicker, "CLUSTERS", 2)
    flames = _flames(tmp_path, [(300, 300), (310, 305), (320, 310), (1500, 800)])
    frames = _series(tmp_path / "f", hz=3.0, amp=0.08, box=(50, 50, 130, 130))
    result = flicker.analyze(frames, "cog_wide", FPS, flames)
    assert result["weight"] == 3
    assert result["anchor"] == [310.0, 305.0]


def test_cli_exit_codes_and_json(tmp_path: Path, capsys):
    good = _series(tmp_path / "good", hz=3.0, amp=0.08)
    bad = _series(tmp_path / "bad", hz=9.0, amp=0.08)
    flames = str(_flames(tmp_path))
    base = ["--camera", "cog_wide", "--flames", flames]
    assert flicker.main(["--frames-dir", str(good), *base, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert flicker.main(["--frames-dir", str(bad), *base]) == 1
    assert "passed=False" in capsys.readouterr().out


def test_cli_usage_errors_exit_two(tmp_path: Path, capsys):
    good = _series(tmp_path / "good", hz=3.0, amp=0.08, n=12)
    flames = str(_flames(tmp_path))
    empty = tmp_path / "empty"
    empty.mkdir()
    assert (
        flicker.main(["--frames-dir", str(empty), "--camera", "cog_wide", "--flames", flames]) == 2
    )
    assert flicker.main(["--frames-dir", str(good), "--camera", "nope", "--flames", flames]) == 2
    missing = str(tmp_path / "missing.json")
    assert (
        flicker.main(["--frames-dir", str(good), "--camera", "cog_wide", "--flames", missing]) == 2
    )
    few = _series(tmp_path / "few", hz=3.0, amp=0.08, n=4)
    assert flicker.main(["--frames-dir", str(few), "--camera", "cog_wide", "--flames", flames]) == 2
    assert flicker.main(["--camera", "cog_wide"]) == 2
    assert "flicker:" in capsys.readouterr().err


def test_detrend_removes_drift_and_the_peak_ignores_dc():
    drift = [100 + 0.5 * i + 4 * math.sin(2 * math.pi * 2.0 * i / FPS) for i in range(96)]
    assert flicker.strongest_bin_hz(drift, FPS) == pytest.approx(2.0, abs=0.01)
