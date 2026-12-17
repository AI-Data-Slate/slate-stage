"""qa.glass and qa.post_delta on synthetic images."""

from __future__ import annotations

import json

import pytest
from PIL import Image, ImageDraw

from slate_stage.qa import glass, post_delta
from slate_stage.qa.ssim import UsageError


def _frame_with_glass(color, size=(960, 540)) -> Image.Image:
    img = Image.new("RGB", size, (10, 10, 10))
    k = size[0] / 1920
    ImageDraw.Draw(img).rectangle((314 * k, 206 * k, 1084 * k, 790 * k), fill=color)
    return img


def test_green_glass_passes():
    result = glass.check(_frame_with_glass((40, 200, 70)), "cog_wide")
    assert result["passed"] and not result["skipped"]
    assert result["mean_luma"] >= 40


def test_dark_glass_fails():
    result = glass.check(_frame_with_glass((5, 20, 8)), "cog_wide")
    assert not result["passed"]


def test_grey_glass_fails_green_ratio():
    result = glass.check(_frame_with_glass((150, 150, 150)), "cog_wide")
    assert not result["passed"]


def test_glass_not_in_frame_is_skipped():
    result = glass.check(_frame_with_glass((0, 0, 0), (960, 540)), "cog_close")
    assert result["skipped"] and result["passed"]


def test_cog_feed_green_glass_passes():
    img = Image.new("RGB", (960, 540), (10, 10, 10))
    k = 960 / 1200
    ImageDraw.Draw(img).rectangle((102.4 * k, 89.6 * k, 1334.4 * k, 1024 * k), fill=(40, 200, 70))
    assert glass.check(img, "cog_feed")["passed"]


def test_glass_unknown_camera_is_usage_error():
    with pytest.raises(UsageError):
        glass.check(_frame_with_glass((0, 255, 0)), "nope")


def test_glass_cli_exit_codes_and_json(tmp_path, capsys):
    good, bad = tmp_path / "good.png", tmp_path / "bad.png"
    _frame_with_glass((40, 200, 70)).save(good)
    _frame_with_glass((5, 20, 8)).save(bad)
    assert glass.main(["--frame", str(good), "--camera", "cog_wide", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert glass.main(["--frame", str(bad), "--camera", "cog_wide"]) == 1
    assert glass.main(["--frame", str(tmp_path / "missing.png"), "--camera", "cog_wide"]) == 2
    assert glass.main(["--frame", str(good), "--camera", "bogus"]) == 2
    assert glass.main([]) == 2


def _vignetted(strength: float, size=(320, 180)) -> Image.Image:
    img = Image.new("RGB", size)
    w, h = size
    half = (w * w + h * h) ** 0.5 / 2
    px = img.load()
    for y in range(h):
        for x in range(w):
            r = (((x - w / 2) ** 2 + (y - h / 2) ** 2) ** 0.5) / half
            v = int(200 * (1 - strength * r * r))
            px[x, y] = (v, v, v)
    return img


def test_post_delta_passes_when_corners_darken_a_little():
    result = post_delta.compare(_vignetted(0.15), _vignetted(0.0))
    assert result["passed"]
    assert result["ratio_drop"] >= 0.03
    assert 0.3 <= result["mean_abs_luma_diff"] <= 20.0


def test_post_delta_fails_identical_frames():
    result = post_delta.compare(_vignetted(0.0), _vignetted(0.0))
    assert not result["passed"]


def test_post_delta_fails_when_change_is_too_large():
    result = post_delta.compare(_vignetted(0.95), _vignetted(0.0))
    assert not result["passed"]
    assert result["mean_abs_luma_diff"] > 20.0


def test_post_delta_size_mismatch_is_usage_error():
    with pytest.raises(UsageError):
        post_delta.compare(_vignetted(0.3, (320, 180)), _vignetted(0.0, (160, 90)))


def test_post_delta_cli(tmp_path, capsys):
    on, off = tmp_path / "on.png", tmp_path / "off.png"
    _vignetted(0.15).save(on)
    _vignetted(0.0).save(off)
    assert post_delta.main(["--on", str(on), "--off", str(off), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert post_delta.main(["--on", str(off), "--off", str(off)]) == 1
    assert post_delta.main(["--on", str(on), "--off", str(tmp_path / "x.png")]) == 2


def _receipt_glass() -> Image.Image:
    img = _frame_with_glass((4, 16, 8))
    draw = ImageDraw.Draw(img)
    k = 960 / 1920
    for i in range(5):  # bone quote lines
        y = (260 + i * 90) * k
        draw.rectangle((400 * k, y, 1000 * k, y + 40 * k), fill=(238, 228, 200))
    draw.rectangle((400 * k, 230 * k, 800 * k, 250 * k), fill=(244, 182, 68))  # amber kicker
    draw.rectangle((330 * k, 220 * k, 1070 * k, 780 * k), outline=(60, 220, 110), width=6)
    return img


def test_receipt_tone_accepts_emerald_glass_with_bone_and_amber_lines():
    assert glass.check(_receipt_glass(), "cog_wide", tone="receipt")["passed"]


def test_receipt_tone_still_rejects_dark_grey_and_magenta():
    for colour in ((5, 20, 8), (150, 150, 150), (255, 0, 255)):
        result = glass.check(_frame_with_glass(colour), "cog_wide", tone="receipt")
        assert not result["passed"], colour


def test_unknown_tone_is_usage_error():
    with pytest.raises(UsageError):
        glass.check(_frame_with_glass((40, 200, 70)), "cog_wide", tone="blue")


def test_glass_cli_tone_flag(tmp_path):
    path = tmp_path / "g.png"
    _receipt_glass().save(path)
    base = ["--frame", str(path), "--camera", "cog_wide"]
    assert glass.main([*base, "--tone", "receipt"]) == 0
    assert glass.main([*base, "--tone", "nope"]) == 2


# --- portrait_wide (9:16 Shorts frame) --------------------------------------------------------
def _portrait_frame(color, size=(540, 960)) -> Image.Image:
    from slate_stage.sets.reliquary_math import PORTRAIT_H, PORTRAIT_W, portrait_glass_rect_in_frame

    img = Image.new("RGB", size, (10, 10, 10))
    x0, y0, x1, y1 = portrait_glass_rect_in_frame()
    kx, ky = size[0] / PORTRAIT_W, size[1] / PORTRAIT_H
    ImageDraw.Draw(img).rectangle((x0 * kx, y0 * ky, x1 * kx, y1 * ky), fill=color)
    return img


def test_portrait_wide_green_glass_passes_and_dark_fails():
    ok = glass.check(_portrait_frame((40, 200, 70)), "portrait_wide")
    assert ok["passed"] and not ok["skipped"]
    assert not glass.check(_portrait_frame((5, 20, 8)), "portrait_wide")["passed"]


def test_portrait_wide_receipt_tone_accepts_emerald_and_rejects_magenta():
    assert glass.check(_portrait_frame((120, 200, 110)), "portrait_wide", "receipt")["passed"]
    assert not glass.check(_portrait_frame((200, 60, 200)), "portrait_wide", "receipt")["passed"]


def test_portrait_wide_rect_scales_with_frame_size():
    a = glass._rect("portrait_wide", (1080, 1920))
    b = glass._rect("portrait_wide", (540, 960))
    assert [round(v / 2, 3) for v in a] == pytest.approx([round(v, 3) for v in b])


def test_portrait_wide_cli(tmp_path):
    png = tmp_path / "f.png"
    _portrait_frame((40, 200, 70)).save(png)
    assert glass.main(["--frame", str(png), "--camera", "portrait_wide", "--json"]) == 0
    assert glass.main(["--frame", str(png), "--camera", "nope"]) == 2


@pytest.mark.parametrize("camera", ["cog_close", "cog_gap"])
def test_require_visible_fails_when_off_screen(camera):
    frame = _frame_with_glass((0, 0, 0))
    soft = glass.check(frame, camera)
    strict = glass.check(frame, camera, require_visible=True)
    if soft["skipped"]:
        assert soft["passed"] and strict["skipped"] and not strict["passed"]


def test_require_visible_cog_close_is_strict():
    result = glass.check(_frame_with_glass((0, 0, 0)), "cog_close", require_visible=True)
    assert result["skipped"] and not result["passed"]


@pytest.mark.parametrize("camera", ["cog_wide", "cog_feed"])
def test_require_visible_keeps_visible_glass_passing(camera):
    k = 960 / 1200 if camera == "cog_feed" else 0.5
    img = Image.new("RGB", (960, 540), (10, 10, 10))
    rect = (
        (102.4 * k, 89.6 * k, 1334.4 * k, 1024 * k)
        if camera == "cog_feed"
        else (157, 103, 542, 395)
    )
    ImageDraw.Draw(img).rectangle(rect, fill=(40, 200, 70))
    assert glass.check(img, camera, require_visible=True)["passed"]


def test_tone_image_accepts_photo_and_rejects_magenta_and_dark():
    assert glass.check(_frame_with_glass((120, 140, 110)), "cog_wide", "image")["passed"]
    assert not glass.check(_frame_with_glass((200, 40, 200)), "cog_wide", "image")["passed"]
    assert not glass.check(_frame_with_glass((5, 6, 5)), "cog_wide", "image")["passed"]
