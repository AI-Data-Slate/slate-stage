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


# --- 1080p ring gate: real-3D bezel bloom / embers tolerated, clipped ink still caught -------

CAMERAS = ["cog_wide", "cog_feed"]
EMBER_CORE, EMBER_HALO, BLOOM = (255, 255, 190), (224, 180, 108), (185, 134, 58)


def _px(frame: Image.Image, x0: int, y0: int, x1: int, y1: int, color) -> None:
    ImageDraw.Draw(frame).rectangle((x0, y0, x1, y1), fill=color)


def _ember(frame: Image.Image, x: int, y: int) -> None:
    """5x5 warm quad with its top-left at (x, y): halo ring around a 3x3 core."""
    _px(frame, x, y, x + 4, y + 4, EMBER_HALO)
    _px(frame, x + 1, y + 1, x + 3, y + 3, EMBER_CORE)


def _add_3d_artifacts(frame: Image.Image, camera: str) -> None:
    gx0, gy0, gx1, gy1 = glass_rect_in_camera(camera)
    if camera == "cog_wide":  # candle bloom hugs the lower-right of the glass edge
        _px(frame, gx1 - 1, gy1 - 31, gx1 - 1, gy1 - 2, BLOOM)
    else:
        _px(frame, gx1 - 32, gy1 - 1, gx1 - 3, gy1 - 1, BLOOM)
    mid = (gy0 + gy1) // 2
    _ember(frame, gx1 - 2, mid - 2)  # straddles the glass edge (depth 0..1)
    _ember(frame, gx1 - 12, mid + 60)  # 7 px inside: smears into the 390p ring


def _image_card() -> Image.Image:
    photo = Image.effect_noise((200, 150), 60).convert("RGB")
    photo = Image.blend(photo, Image.new("RGB", photo.size, (90, 160, 90)), 0.4)
    img = Image.new("RGB", (1280, 960), (8, 54, 14))
    img.paste(photo.resize((1100, 800)), (90, 80))
    return img


def _card_frame(camera: str, kind: str) -> Image.Image:
    if kind == "image":
        return _frame(_image_card(), camera)
    img, _ = gl.render_card(FIX[kind], camera=camera)
    return _frame(img, camera)


@pytest.mark.parametrize("camera", CAMERAS)
@pytest.mark.parametrize("kind", ["ordinary_copy", "attributed_quote", "image"])
def test_3d_bloom_and_embers_pass(camera, kind):
    frame = _card_frame(camera, kind)
    _add_3d_artifacts(frame, camera)
    res = tr.check(frame, camera, "copy", kind)
    full = res["sizes"]["1080"]
    assert res["passed"] is True, res
    assert full["ring_passed"] is True
    assert full["ring_phosphor_px"] == 0
    assert full["ring_inner_max_run_px"] <= 10
    assert full["ring_ink_px"] > 0  # diagnostics still reported
    assert res["sizes"]["390"]["passed"] is True


@pytest.mark.parametrize("camera", CAMERAS)
def test_phone_ring_is_diagnostic_only(camera):
    frame = _card_frame(camera, "ordinary_copy")
    _add_3d_artifacts(frame, camera)
    res = tr.check(frame, camera, "copy", "ordinary_copy")
    phone = res["sizes"]["390"]
    assert phone["ring_passed"] is True and "ring_ink_px" in phone


@pytest.mark.parametrize("camera", CAMERAS)
def test_small_phosphor_dot_on_ring_fails(camera):
    frame = _card_frame(camera, "ordinary_copy")
    gx0, gy0, gx1, gy1 = glass_rect_in_camera(camera)
    y = (gy0 + gy1) // 2
    _px(frame, gx1 - 3, y, gx1 - 1, y + 2, gl.CORE)
    res = tr.check(frame, camera, "copy", "ordinary_copy")
    full = res["sizes"]["1080"]
    assert res["passed"] is False
    assert full["ring_phosphor_px"] > 0 and full["ring_passed"] is False


def test_core_outline_reports_phosphor():
    img, _ = gl.render_card(FIX["ordinary_copy"], camera="cog_wide")
    ImageDraw.Draw(img).rectangle((0, 0, 1279, 959), outline=gl.CORE, width=3)
    res = tr.check(_frame(img, "cog_wide"), "cog_wide", "copy", "ordinary_copy")
    full = res["sizes"]["1080"]
    assert full["ring_phosphor_px"] > 0 and full["ring_passed"] is False


@pytest.mark.parametrize("camera", CAMERAS)
@pytest.mark.parametrize("color", ["CORE", "BONE", "AMBER", "RED"])
def test_clipped_glyph_any_color_fails(camera, color):
    frame = _card_frame(camera, "ordinary_copy")
    gx0, gy0, gx1, gy1 = glass_rect_in_camera(camera)
    y = (gy0 + gy1) // 2
    _px(frame, gx1 - 5, y, gx1 - 1, y + 29, getattr(gl, color))
    res = tr.check(frame, camera, "copy", "ordinary_copy")
    full = res["sizes"]["1080"]
    assert res["passed"] is False
    assert full["ring_inner_max_run_px"] > 10 and full["ring_passed"] is False


def test_thin_amber_outline_fails_on_outer_ratio():
    img, _ = gl.render_card(FIX["ordinary_copy"], camera="cog_wide")
    ImageDraw.Draw(img).rectangle((0, 0, 1279, 959), outline=gl.AMBER, width=1)
    res = tr.check(_frame(img, "cog_wide"), "cog_wide", "copy", "ordinary_copy")
    full = res["sizes"]["1080"]
    assert res["passed"] is False
    assert full["ring_ink_ratio"] > 0.02


def test_scattered_inner_specks_fail_on_inner_ratio():
    frame = _card_frame("cog_wide", "ordinary_copy")
    gx0, gy0, gx1, gy1 = glass_rect_in_camera("cog_wide")
    for i in range(6):
        _px(frame, gx1 - 5, gy0 + 40 + i * 80, gx1 - 1, gy0 + 44 + i * 80, EMBER_HALO)
    res = tr.check(frame, "cog_wide", "copy", "ordinary_copy")
    full = res["sizes"]["1080"]
    assert full["ring_inner_max_run_px"] <= 10
    assert full["ring_inner_ratio"] > 0.005
    assert res["passed"] is False


@pytest.mark.parametrize("camera", CAMERAS)
def test_overflowing_image_card_fails(camera):
    photo = Image.effect_noise((1280, 960), 60).convert("RGB")
    photo = Image.blend(photo, Image.new("RGB", photo.size, (90, 160, 90)), 0.4)
    res = tr.check(_frame(photo, camera), camera, "copy", "image")
    assert res["passed"] is False
    assert res["sizes"]["1080"]["ring_passed"] is False


def test_degenerate_ring_has_no_zero_division():
    tiny = Image.new("RGB", (4, 4), (0, 0, 0))
    out = tr._ring_stats(tiny.tobytes(), 4, 4, [0.0] * 16, 1.0, (0, 0, 0, 0))
    assert out["ring_inner_ratio"] == 0.0 and out["ring_ink_ratio"] == 0.0


# --- adversarial coverage: what the ring gate does NOT catch (stated for independent review) --
# The tests below pin current behaviour, including misses. A detector accepting a frame is not
# evidence that the frame is more readable; these document the gate's blind spots.


@pytest.mark.parametrize("camera", CAMERAS)
def test_known_gap_small_clipped_amber_punctuation_passes(camera):
    """MISS: a clipped warm 'period/comma' (<=10 px run, <0.5% of depth-1) is tolerated."""
    frame = _card_frame(camera, "ordinary_copy")
    gx0, gy0, gx1, gy1 = glass_rect_in_camera(camera)
    y = (gy0 + gy1) // 2
    _px(frame, gx1 - 4, y, gx1 - 1, y + 7, gl.AMBER)
    res = tr.check(frame, camera, "copy", "ordinary_copy")
    full = res["sizes"]["1080"]
    assert 0 < full["ring_inner_max_run_px"] <= 10
    assert full["ring_passed"] is True


@pytest.mark.parametrize("camera", CAMERAS)
def test_known_gap_short_outermost_stroke_passes_but_long_one_fails(camera):
    """MISS below 2% of the ring: a warm stroke on depth 0 only is invisible to the run rule."""
    gx0, gy0, gx1, gy1 = glass_rect_in_camera(camera)
    y = (gy0 + gy1) // 2
    short = _card_frame(camera, "ordinary_copy")
    _px(short, gx1 - 1, y, gx1 - 1, y + 59, gl.AMBER)
    s_res = tr.check(short, camera, "copy", "ordinary_copy")["sizes"]["1080"]
    assert s_res["ring_inner_px"] == 0 and 0 < s_res["ring_ink_ratio"] <= 0.02
    assert s_res["ring_passed"] is True
    long = _card_frame(camera, "ordinary_copy")
    _px(long, gx1 - 1, gy0 + 2, gx1 - 1, gy1 - 3, gl.AMBER)  # full-height outer edge stroke
    l_res = tr.check(long, camera, "copy", "ordinary_copy")
    assert l_res["passed"] is False
    assert l_res["sizes"]["1080"]["ring_ink_ratio"] > 0.02


@pytest.mark.parametrize("camera", CAMERAS)
def test_known_gap_phone_only_bleed_is_not_gated(camera):
    """MISS by design: light 3-10 px inside the glass smears into the 390 ring; only reported."""
    frame = _card_frame(camera, "ordinary_copy")
    gx0, gy0, gx1, gy1 = glass_rect_in_camera(camera)
    y = (gy0 + gy1) // 2
    _px(frame, gx1 - 10, y, gx1 - 4, y + 79, gl.AMBER)
    res = tr.check(frame, camera, "copy", "ordinary_copy")
    assert res["sizes"]["1080"]["ring_ink_px"] == 0
    assert res["sizes"]["390"]["ring_ink_px"] > 0
    assert res["sizes"]["390"]["ring_passed"] is True and res["passed"] is True


# --- set-aware glass rect: standalone mechanicus_screen_v1 vs painted reliquary ---------------

MS = "mechanicus_screen_v1"


def _ms_frame(card: Image.Image, camera: str, set_ref: str = MS) -> Image.Image:
    from slate_stage.sets.reliquary_math import glass_rect_for_set

    frame = Image.new("RGB", FULL, (10, 10, 10))
    x0, y0, x1, y1 = glass_rect_for_set(set_ref, camera)
    frame.paste(card.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS), (x0, y0))
    return frame


def test_mechanicus_feed_rect_is_not_the_legacy_painted_rect():
    from slate_stage.sets.reliquary_math import glass_rect_for_set

    assert glass_rect_for_set(None, "cog_feed") == (102, 90, 1334, 1024)
    assert glass_rect_for_set("reliquary_v1", "cog_feed") == (102, 90, 1334, 1024)
    assert glass_rect_for_set("reliquary_mechanicus_v1", "cog_feed") == (102, 90, 1334, 1024)
    x0, y0, x1, y1 = glass_rect_for_set(MS, "cog_feed")
    assert (x0 + x1) // 2 == 960 and abs((y0 + y1) // 2 - 540) <= 20  # on the feed camera axis
    assert 0.70 <= (x1 - x0) / FULL[0] <= 0.80 and y0 >= 0


@pytest.mark.parametrize("kind", ["attributed_quote", "ordinary_copy"])
def test_unclipped_mechanicus_feed_passes_with_its_own_rect(kind):
    img, _ = gl.render_card(FIX[kind], camera="cog_feed")
    res = tr.check(_ms_frame(img, "cog_feed"), "cog_feed", "receipt", kind, set_ref=MS)
    full = res["sizes"]["1080"]
    assert res["passed"], res
    assert full["ring_passed"] and full["line_band_height_px"] >= 22


def test_mechanicus_feed_judged_on_the_legacy_rect_is_the_old_false_failure():
    img, _ = gl.render_card(FIX["attributed_quote"], camera="cog_feed")
    frame = _ms_frame(img, "cog_feed")
    assert tr.check(frame, "cog_feed", "receipt", "attributed_quote", set_ref=MS)["passed"]
    legacy = tr.check(frame, "cog_feed", "receipt", "attributed_quote")  # no set_ref: painted rect
    assert legacy["passed"] is False  # thresholds unchanged: only the rect was wrong


def test_clipped_cog_wide_still_fails_on_the_painted_rect():
    """A real clipped wide card (text running into the glass edge) fails; thresholds untouched."""
    img, _ = gl.render_card(FIX["ordinary_copy"], camera="cog_wide")
    frame = _ms_frame(img, "cog_wide", "reliquary_mechanicus_v1")
    ok = tr.check(frame, "cog_wide", "copy", "ordinary_copy", set_ref="reliquary_mechanicus_v1")
    assert ok["passed"], ok
    gx0, gy0, gx1, gy1 = glass_rect_in_camera("cog_wide")
    cy = (gy0 + gy1) // 2
    for y in range(cy - 60, cy + 60, 30):  # three bright lines cut by both glass edges
        _px(frame, gx0, y, gx0 + 30, y + 18, gl.CORE)
        _px(frame, gx1 - 30, y, gx1 - 1, y + 18, gl.CORE)
    bad = tr.check(frame, "cog_wide", "copy", "ordinary_copy", set_ref="reliquary_mechanicus_v1")
    assert bad["passed"] is False
    assert bad["sizes"]["1080"]["ring_passed"] is False


def test_cli_set_ref(tmp_path):
    img, _ = gl.render_card(FIX["attributed_quote"], camera="cog_feed")
    ok = tmp_path / "feed.png"
    _ms_frame(img, "cog_feed").save(ok)
    base = ["--frame", str(ok), "--camera", "cog_feed", "--display", "receipt"]
    base += ["--layout-kind", "attributed_quote"]
    assert tr.main([*base, "--set-ref", MS]) == 0
    assert tr.main(base) == 1
