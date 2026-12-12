from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from slate_stage.qa import ssim


def _save(path: Path, size=(32, 32), color=(10, 20, 30), noise=False):
    img = Image.new("RGB", size, color)
    if noise:
        px = img.load()
        for y in range(size[1]):
            for x in range(size[0]):
                v = (x * 37 + y * 91) % 256
                px[x, y] = (v, 255 - v, (v * 3) % 256)
    img.save(path)


def _dirs(tmp_path, ref_noise=True, test_noise=True, frames=(1, 2)):
    ref, test = tmp_path / "ref", tmp_path / "test"
    ref.mkdir()
    test.mkdir()
    for n in frames:
        _save(ref / f"frame{n:04d}.png", noise=ref_noise)
        _save(test / f"frame{n:04d}.png", noise=test_noise)
    return ref, test


def test_identical_images_score_one(tmp_path):
    ref, test = _dirs(tmp_path)
    res = ssim.compare(ref, test, [1, 2])
    assert res["mean"] == pytest.approx(1.0)
    assert res["worst"] == pytest.approx(1.0)
    assert set(res["frames"]) == {"1", "2"}


def test_different_images_score_low(tmp_path):
    ref, test = _dirs(tmp_path, ref_noise=True, test_noise=False)
    assert ssim.compare(ref, test, [1])["mean"] < 0.5


def test_ssim_known_constant_value():
    # Two flat 8x8 windows: luma 0 vs 255 -> SSIM = C1 / (L^2 ... ) is tiny.
    a = [[0.0] * 8 for _ in range(8)]
    b = [[255.0] * 8 for _ in range(8)]
    assert ssim.ssim_luma(a, a) == pytest.approx(1.0)
    assert ssim.ssim_luma(a, b) < 0.01


def test_cli_exit_codes(tmp_path, capsys):
    ref, test = _dirs(tmp_path)
    argv = ["--ref", str(ref), "--test", str(test), "--frames", "1,2", "--json"]
    assert ssim.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True and out["threshold"] == 0.97
    assert set(out) == {"mean", "worst", "frames", "threshold", "passed"}

    ref2, test2 = tmp_path / "r2", tmp_path / "t2"
    ref2.mkdir()
    test2.mkdir()
    _save(ref2 / "frame0001.png", noise=True)
    _save(test2 / "frame0001.png", noise=False)
    assert ssim.main(["--ref", str(ref2), "--test", str(test2), "--frames", "1"]) == 1


def test_cli_missing_frame_is_usage_error(tmp_path):
    ref, test = _dirs(tmp_path)
    assert ssim.main(["--ref", str(ref), "--test", str(test), "--frames", "9"]) == 2


def test_cli_bad_frames_is_usage_error(tmp_path):
    ref, test = _dirs(tmp_path)
    assert ssim.main(["--ref", str(ref), "--test", str(test), "--frames", "a,b"]) == 2


def test_size_mismatch_is_usage_error(tmp_path):
    ref, test = _dirs(tmp_path)
    _save(test / "frame0001.png", size=(16, 16))
    assert ssim.main(["--ref", str(ref), "--test", str(test), "--frames", "1"]) == 2
