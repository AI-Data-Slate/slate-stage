"""Plate parity gate on synthetic images (never the real plate)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from slate_stage.qa import plate_parity
from slate_stage.qa.ssim import UsageError
from slate_stage.sets.reliquary_math import BOXES

PLATE_SIZE = (688, 384)  # 1/4 of the 2752x1536 plate


def _plate() -> Image.Image:
    img = Image.new("RGB", PLATE_SIZE, (30, 40, 50))
    draw = ImageDraw.Draw(img)
    for i in range(0, PLATE_SIZE[0], 24):
        draw.rectangle((i, 0, i + 11, PLATE_SIZE[1]), fill=(120 + i % 100, 90, 60 + i % 80))
    for j in range(0, PLATE_SIZE[1], 20):
        draw.line((0, j, PLATE_SIZE[0], j), fill=(200, 180, 10), width=2)
    return img


def _wide_frame(plate: Image.Image) -> Image.Image:
    """What the wide camera renders: the plate scaled to the frame, black below it."""
    frame = Image.new("RGB", (1920, 1080), (0, 0, 0))
    height = round(1920 * plate.height / plate.width)
    frame.paste(plate.resize((1920, height), Image.Resampling.LANCZOS), (0, 0))
    return frame


def test_plate_crop_is_black_below_the_plate_on_the_wide_camera():
    crop = plate_parity.plate_crop(_plate(), BOXES["cog_wide"])
    assert crop.size == plate_parity.CELL
    assert crop.getpixel((240, 269)) == (0, 0, 0)  # the 8.4 empty frame px at the bottom
    assert crop.getpixel((240, 130)) != (0, 0, 0)


def test_identical_content_passes_on_every_camera():
    plate = _plate()
    for camera, box in BOXES.items():
        crop = plate_parity.plate_crop(plate, box).resize((1920, 1080))
        result = plate_parity.compare(crop, plate, camera)
        assert result["passed"], (camera, result)
        assert result["ssim"] > 0.95
        assert result["mean_luma_ratio"] == pytest.approx(1.0, abs=0.02)


def test_wide_frame_of_the_plate_passes():
    plate = _plate()
    result = plate_parity.compare(_wide_frame(plate), plate, "cog_wide")
    assert result["passed"]
    assert set(result) == {
        "camera", "ssim", "mean_luma_frame", "mean_luma_plate", "mean_luma_ratio", "passed",
    }  # fmt: skip


def test_dark_frame_fails_on_luma_and_ssim():
    plate = _plate()
    dark = Image.eval(_wide_frame(plate), lambda v: v // 3)
    result = plate_parity.compare(dark, plate, "cog_wide")
    assert not result["passed"]
    assert result["mean_luma_ratio"] < 0.9


def test_mask_glass_ignores_the_glass_rect_only():
    plate = _plate()
    frame = _wide_frame(plate)
    left, top, right, bottom = plate_parity.glass_rect_in_camera("cog_wide")
    ImageDraw.Draw(frame).rectangle(
        (left * 4, top * 4, right * 4, bottom * 4), fill=(0, 255, 0)
    )  # a painted-over glass
    assert not plate_parity.compare(frame, plate, "cog_wide")["passed"]
    assert plate_parity.compare(frame, plate, "cog_wide", mask_glass=True)["passed"]


def test_glass_rect_projection_matches_the_aired_feed_rect():
    # the glass [314,206,1084,790] under cog_feed is the aired [102,90,1334,1024] (at 1920 px)
    left, top, right, bottom = plate_parity.glass_rect_in_camera("cog_feed", size=(1920, 1080))
    assert (left, top, right, bottom) == (102, 90, 1334, 1024)


def test_unknown_camera_is_a_usage_error():
    with pytest.raises(UsageError):
        plate_parity.compare(_plate(), _plate(), "cog_nope")


def test_cli_exit_codes_and_json(tmp_path: Path, capsys):
    plate = _plate()
    plate_path, frame_path = tmp_path / "plate.png", tmp_path / "frame.png"
    plate.save(plate_path)
    _wide_frame(plate).save(frame_path)
    base = ["--frame", str(frame_path), "--camera", "cog_wide", "--plate", str(plate_path)]
    assert plate_parity.main([*base, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert plate_parity.main([*base, "--min", "1.01"]) == 1
    assert plate_parity.main([*base, "--ratio", "2,3"]) == 1
    assert plate_parity.main([*base, "--ratio", "bad"]) == 2
    assert plate_parity.main(["--frame", str(tmp_path / "nope.png"), "--camera", "cog_wide"]) == 2
    assert plate_parity.main(["--camera", "cog_wide"]) == 2
    unknown = ["--frame", str(frame_path), "--camera", "cog_nope", "--plate", str(plate_path)]
    assert plate_parity.main(unknown) == 2
