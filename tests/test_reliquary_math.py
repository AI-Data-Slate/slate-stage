"""Reliquary geometry matches the SS-SET1 doc tables and reprojects like the aired crops."""

from __future__ import annotations

import pytest

from slate_stage.qa.geometry import camera_basis, project
from slate_stage.sets import reliquary_math as rm

LENS_TABLE = {
    "cog_wide": (50.000, 0.00000, 0.00000),
    "cog_close": (152.381, 1.02381, 0.38542),
    "cog_gap": (200.000, 0.66667, 0.32292),
    "cog_feed": (80.000, -0.09167, 0.04375),
}
LAYER_TABLE = {
    "wall": (2.6, 7.6320, 4.2597, 3.4965, -0.7632),
    "housing": (1.6, 6.9120, 3.8579, 3.2940, -0.5639),
    "candles": (0.6, 6.1920, 3.4560, 3.0915, -0.3645),
    "foreground": (-0.4, 5.4720, 3.0541, 2.8890, -0.1651),
}


def test_station():
    assert rm.STATION["position"] == (0.0, -8.0, 1.35)
    assert rm.STATION["rotation"] == (90.0, 0.0, 0.0)


@pytest.mark.parametrize("cam", LENS_TABLE)
def test_lens_shift_table(cam):
    lens, sx, sy = LENS_TABLE[cam]
    c = rm.camera_for(cam)
    assert c["lens_mm"] == pytest.approx(lens, abs=1e-3)
    assert c["shift"][0] == pytest.approx(sx, abs=1e-3)
    assert c["shift"][1] == pytest.approx(sy, abs=1e-3)
    assert c["position"] == rm.STATION["position"]
    assert c["rotation"] == rm.STATION["rotation"]


@pytest.mark.parametrize("name", LAYER_TABLE)
def test_layer_table(name):
    y, w, h, top, bottom = LAYER_TABLE[name]
    c = rm.layer_card(name)
    assert c["y"] == y
    assert c["width"] == pytest.approx(w, abs=1e-3)
    assert c["height"] == pytest.approx(h, abs=1e-3)
    assert c["top_z"] == pytest.approx(top, abs=1e-3)
    assert c["bottom_z"] == pytest.approx(bottom, abs=1e-3)
    assert c["opaque"] == (name == "wall")


def test_glass_rect_world():
    g = rm.glass_rect_world()
    assert pytest.approx(1.58) == rm.GLASS_Y
    assert g["x"][0] == pytest.approx(-2.3208, abs=1e-3)
    assert g["x"][1] == pytest.approx(0.4455, abs=1e-3)
    assert g["z"][0] == pytest.approx(0.4519, abs=1e-3)
    assert g["z"][1] == pytest.approx(2.5499, abs=1e-3)


def _project(cam_id, point):
    c = rm.camera_for(cam_id)
    basis = camera_basis(c["position"], c["rotation"])
    return project(point, c["position"], basis, 1920, 1080, c["lens_mm"], c["shift"])


@pytest.mark.parametrize("cam", LENS_TABLE)
@pytest.mark.parametrize("name", LAYER_TABLE)
def test_layer_corners_reproject_like_crop(cam, name):
    card = rm.layer_card(name)
    x0, y0, x1, y1 = rm.BOXES[cam]
    w = x1 - x0
    pts = [
        (sx * card["width"] / 2, card["y"], z)
        for sx in (-1, 0, 1)
        for z in (card["top_z"], card["center_z"], card["bottom_z"])
    ]
    for p in pts:
        wide = _project("cog_wide", p)
        got = _project(cam, p)
        want = ((wide[0] - x0) * 1920 / w, (wide[1] - y0) * 1920 / w)
        assert got == pytest.approx(want, abs=1e-6)


def test_layer_card_fills_wide_frame_top_aligned():
    for name in rm.LAYERS:
        card = rm.layer_card(name)
        left = _project("cog_wide", (-card["width"] / 2, card["y"], card["top_z"]))
        right_bottom = _project("cog_wide", (card["width"] / 2, card["y"], card["bottom_z"]))
        assert left == pytest.approx((0.0, 0.0), abs=1e-6)
        assert right_bottom[0] == pytest.approx(1920.0, abs=1e-6)
        assert right_bottom[1] == pytest.approx(1920 * 1536 / 2752, abs=1e-6)  # ~1071.6


def test_glass_projects_to_aired_rects():
    g = rm.glass_rect_world()
    corners = [(g["x"][0], rm.GLASS_Y, g["z"][1]), (g["x"][1], rm.GLASS_Y, g["z"][0])]
    wide = [_project("cog_wide", c) for c in corners]
    assert wide[0] == pytest.approx((314, 206), abs=1e-6)
    assert wide[1] == pytest.approx((1084, 790), abs=1e-6)
    feed = [_project("cog_feed", c) for c in corners]
    assert feed[0] == pytest.approx((102.4, 89.6), abs=0.1)
    assert feed[1] == pytest.approx((1334.4, 1024.0), abs=0.1)


def test_frame_to_world_roundtrip():
    p = rm.frame_to_world(500.0, 300.0, 0.6)
    assert _project("cog_wide", p) == pytest.approx((500.0, 300.0), abs=1e-6)


def test_frame_h_m_at_is_the_wide_frame_height_in_metres_at_depth_y():
    # cog_wide: SCALE * (y + 8) * 1080 / 1920 metres of world per frame height.
    assert rm.frame_h_m_at("cog_wide", 0.0) == pytest.approx(0.72 * 8.0 * 1080 / 1920)
    assert rm.frame_h_m_at("cog_wide", 0.6) == pytest.approx(0.72 * 8.6 * 1080 / 1920)


def test_frame_h_m_at_shrinks_with_the_punch_in_crop_width():
    wide = rm.frame_h_m_at("cog_wide", 0.08)
    for camera, box in rm.BOXES.items():
        ratio = (box[2] - box[0]) / rm.FRAME_W
        assert rm.frame_h_m_at(camera, 0.08) == pytest.approx(wide * ratio)


def test_frame_h_m_at_agrees_with_frame_to_world_vertical_extent():
    for y in (-0.4, 0.0, 0.08):
        top = rm.frame_to_world(0, 0, y)[2]
        bottom = rm.frame_to_world(0, rm.FRAME_H, y)[2]
        assert top - bottom == pytest.approx(rm.frame_h_m_at("cog_wide", y))


def test_frame_h_m_at_rejects_unknown_cameras():
    with pytest.raises(KeyError):
        rm.frame_h_m_at("nope", 0.0)
