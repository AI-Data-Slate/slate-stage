"""Full/phone readability QA on cards projected into synthetic camera frames."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from slate_stage import glass_layout as gl
from slate_stage.qa import text_readability as tr
from slate_stage.qa.ssim import UsageError
from slate_stage.sets.reliquary_math import glass_rect_in_camera

FIX = json.loads(
    (Path(__file__).parent / "fixtures" / "glass_layout" / "synthetic_cards.json").read_text()
)
FULL = (1920, 1080)


def _frame(card: Image.Image, camera: str) -> Image.Image:
    frame = Image.new("RGB", FULL, (10, 10, 10))
    x0, y0, x1, y1 = glass_rect_in_camera(camera)
    frame.paste(card.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS), (x0, y0))
    return frame


@pytest.mark.parametrize("kind", ["ordinary_copy", "attributed_quote"])
def test_wide_copy_passes_at_both_sizes(kind):
    img, _ = gl.render_card(FIX[kind], camera="cog_wide")
    res = tr.check(_frame(img, "cog_wide"), "cog_wide", "copy", kind)
    assert res["passed"], res
    assert set(res["sizes"]) == {"1080", "390"}
    assert res["sizes"]["390"]["line_band_height_px"] is None
    assert res["sizes"]["1080"]["line_band_height_px"] >= 22


def test_feed_dense_copy_passes():
    img, _ = gl.render_card(FIX["ordinary_copy_dense"], camera="cog_feed")
    assert tr.check(_frame(img, "cog_feed"), "cog_feed", "copy", "ordinary_copy")["passed"]


def test_low_contrast_text_fails_control():
    img, _ = gl.render_card(FIX["ordinary_copy"], camera="cog_wide")
    washed = Image.blend(img, Image.new("RGB", img.size, gl.BASE), 0.88)
    assert not tr.check(_frame(washed, "cog_wide"), "cog_wide", "copy", "ordinary_copy")["passed"]


def test_ring_ink_fails_control():
    img, _ = gl.render_card(FIX["ordinary_copy"], camera="cog_wide")
    ImageDraw.Draw(img).rectangle((0, 0, 1279, 959), outline=gl.CORE, width=3)
    res = tr.check(_frame(img, "cog_wide"), "cog_wide", "copy", "ordinary_copy")
    assert not res["passed"] and res["sizes"]["1080"]["ring_ink_px"] > 0


def test_empty_card_fails_occupancy():
    blank = gl.background("ordinary_copy")
    res = tr.check(_frame(blank, "cog_wide"), "cog_wide", "copy", "ordinary_copy")
    assert not res["passed"]


def test_image_card_checks():
    photo = Image.effect_noise((200, 150), 60).convert("RGB")
    photo = Image.blend(photo, Image.new("RGB", photo.size, (90, 160, 90)), 0.4)
    img = Image.new("RGB", (1280, 960), (8, 54, 14))
    img.paste(photo.resize((1100, 800)), (90, 80))
    res = tr.check(_frame(img, "cog_wide"), "cog_wide", "copy", "image")
    assert res["sizes"]["1080"]["line_band_height_px"] is None
    assert res["sizes"]["1080"]["mean_luma"] >= 25
    dark = Image.new("RGB", (1280, 960), (2, 8, 3))
    assert not tr.check(_frame(dark, "cog_wide"), "cog_wide", "copy", "image")["passed"]


def test_cog_close_none_is_skipped_without_crop():
    res = tr.check(Image.new("RGB", FULL, (0, 0, 0)), "cog_close", "none", "none")
    assert res["skipped"] and res["passed"]


def test_cog_gap_blank_passes_and_stale_text_fails():
    frame = _frame(gl.blank_card(), "cog_gap")
    assert tr.check(frame, "cog_gap", "none", "none")["passed"]
    stale, _ = gl.render_card(FIX["ordinary_copy"], camera="cog_wide")
    res = tr.check(_frame(stale, "cog_gap"), "cog_gap", "none", "none")
    assert not res["passed"] and res["ink_ratio"] > 0.002


def test_usage_errors():
    frame = Image.new("RGB", FULL)
    with pytest.raises(UsageError):
        tr.check(frame, "nope", "copy", "ordinary_copy")
    with pytest.raises(UsageError):
        tr.check(frame, "cog_wide", "copy", "none")
    with pytest.raises(UsageError):
        tr.check(frame, "cog_wide", "bogus", "ordinary_copy")


def test_cli_exit_codes(tmp_path):
    img, _ = gl.render_card(FIX["ordinary_copy"], camera="cog_wide")
    ok = tmp_path / "ok.png"
    _frame(img, "cog_wide").save(ok)
    base = ["--camera", "cog_wide", "--display", "copy", "--layout-kind", "ordinary_copy"]
    assert tr.main(["--frame", str(ok), *base, "--json"]) == 0
    bad = tmp_path / "bad.png"
    Image.new("RGB", FULL, (10, 10, 10)).save(bad)
    assert tr.main(["--frame", str(bad), *base]) == 1
    assert tr.main(["--frame", str(tmp_path / "no.png"), *base]) == 2


@pytest.mark.parametrize("bright", [(255, 255, 255), (200, 200, 200)])
def test_cog_gap_bright_frame_is_not_blank(bright):
    res = tr.check(Image.new("RGB", FULL, bright), "cog_gap", "none", "none")
    assert not res["passed"] and res["ink_ratio"] > 0.002


@pytest.mark.parametrize("kind", ["ordinary_copy", "attributed_quote", "emblem"])
def test_cog_feed_fixture_cards_pass(kind):
    img, _ = gl.render_card(FIX[kind], camera="cog_feed")
    res = tr.check(
        _frame(img, "cog_feed"), "cog_feed", "copy" if kind != "emblem" else "copy", kind
    )
    assert res["passed"], res
