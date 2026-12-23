"""Chapel light + atmosphere maths: lift, candle banks, burner, plume, embers, glass floor."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

from slate_stage.sets import chapel_math as cm  # noqa: E402
from slate_stage.sets.reliquary_math import (  # noqa: E402
    FRAME_H,
    FRAME_W,
    GLASS_BOX,
    LAYERS,
    STATION_Z,
    _px_to_m,
)


def _project(x: float, y: float, z: float) -> tuple[float, float]:
    s = _px_to_m(y)
    return FRAME_W / 2 + x / s, FRAME_H / 2 - (z - STATION_Z) / s


def _hits_glass(px: float, py: float) -> bool:
    gx0, gy0, gx1, gy1 = GLASS_BOX
    return gx0 < px < gx1 and gy0 < py < gy1


def test_layer_lift_brightens_reliquary_v1_only_and_never_flat():
    assert cm.LIFTED_SETS == ("reliquary_v1", "reliquary_mechanicus_v1")
    lifts = {name: cm.layer_lift("reliquary_v1", name) for name in LAYERS}
    assert all(1.0 < v <= 1.5 for v in lifts.values()), lifts
    assert lifts["wall"] == 1.5  # show-still grade: cog_close wall scored 0.17419 < 0.17471 at 1.45
    assert lifts["wall"] > lifts["foreground"]  # moody: the back wall is lifted more
    assert all(1.0 < cm.layer_lift("reliquary_mechanicus_v1", n) <= 1.5 for n in LAYERS)
    for ref in ("reliquary_portrait_v1", "primus_math_v1"):
        assert all(cm.layer_lift(ref, name) == 1.0 for name in LAYERS)


def test_candle_banks_are_deterministic_painterly_and_off_glass_and_burner():
    banks = cm.candle_banks()
    assert banks == cm.candle_banks()
    assert cm.BANK_DEPTH_Y == -0.47  # in front of the foreground card (-0.4)
    assert len(banks) >= 4
    assert sum(len(b["candles"]) for b in banks) >= 20
    seen = set()
    bx = cm.BURNER_PX[0]
    for bank in banks:
        assert bank["name"] not in seen
        seen.add(bank["name"])
        heights = [c["height_px"] for c in bank["candles"]]
        xs = [c["x_px"] for c in bank["candles"]]
        peak = heights.index(max(heights))
        assert 0 < peak < len(heights) - 1 or len(heights) < 3  # a pile, not a fence
        assert len(set(heights)) > len(heights) // 2
        for c in bank["candles"]:
            # feet on / below the bottom frame edge so no body floats above the ledge
            assert FRAME_H - 8 <= c["base_px"] <= FRAME_H + 30
            assert 0 <= c["x_px"] <= FRAME_W
            assert c["height_px"] > 20 and c["radius_px"] > 4
            top = c["base_px"] - c["height_px"]
            assert not _hits_glass(c["x_px"], top)
            assert abs(c["x_px"] - bx) > 100  # never covers the burner or its plume
        assert max(xs) - min(xs) < 360


def test_candle_bank_flame_indices_are_unique():
    ids = [c["index"] for b in cm.candle_banks() for c in b["candles"]]
    assert len(ids) == len(set(ids))
    assert min(ids) >= cm.BANK_INDEX_BASE


def test_burner_stands_in_front_of_the_foreground_at_x500():
    assert cm.BURNER_PX == (500.0, 1050.0)
    assert cm.BURNER_Y == -0.5 < -0.4  # in front of the foreground card
    bx, by, bz = cm.burner_world()
    fx, fy, fz = cm.burner_foot_world()
    assert (fx, fy) == pytest.approx((bx, by))
    assert bz > fz
    assert _project(fx, fy, fz) == pytest.approx(cm.BURNER_PX)
    profile = cm.burner_profile()
    radii = [r for r, _ in profile]
    heights = [h for _, h in profile]
    assert max(heights) == pytest.approx(bz - fz)
    foot_r, stem_r, lip_r = radii[0], min(radii[2:-2]), max(radii)
    assert foot_r > 2 * stem_r and lip_r > foot_r  # foot and a flared lip
    assert profile[0][1] == 0.0


def test_plume_is_a_short_wispy_winding_column_anchored_at_the_bowl():
    bx, _by, bz = cm.burner_world()
    assert 0.5 <= cm.PLUME_HEIGHT_M <= 0.65
    assert cm.PLUME_SWAY_M <= 0.08
    pts = cm.plume_centerline(0.0)
    assert len(pts) == cm.PLUME_SEGMENTS + 1
    assert pts[0][0] == pytest.approx(bx) and pts[0][2] == pytest.approx(bz)
    zs = [p[2] for p in pts]
    assert zs == sorted(zs) and zs[-1] - zs[0] == pytest.approx(cm.PLUME_HEIGHT_M)
    xs = [p[0] for p in pts]
    deltas = [b - a for a, b in zip(xs, xs[1:], strict=False)]
    assert any(d > 0 for d in deltas) and any(d < 0 for d in deltas)  # winds both ways
    assert max(abs(x - bx) for x in xs) <= 0.12
    assert cm.plume_centerline(0.0) != cm.plume_centerline(1.0)  # it moves
    # scene time incl. start_s: a later clock moves it, the same clock repeats it
    assert cm.plume_centerline(7.5) == cm.plume_centerline(7.5)


def test_plume_card_and_centreline_stay_below_the_glass_in_the_wide_frame():
    x0, y0, x1, y1 = cm.plume_card_px()
    assert x1 - x0 <= 200 and 0 <= x0 < x1 <= FRAME_W
    assert y0 >= GLASS_BOX[3]  # the whole card, width included, is below the glass
    assert y1 <= FRAME_H
    for t in (0.0, 1.3, 2.7, 4.0, 9.1):
        for x, y, z in cm.plume_centerline(t):
            px, py = _project(x, y, z)
            assert y0 <= py <= y1 + 1
            assert not _hits_glass(px, py)
            # the wisp half-width at this height also stays inside the card
            hw = cm.plume_half_width_m((z - cm.burner_world()[2]) / cm.PLUME_HEIGHT_M)
            hw_px = _project(x + hw, y, z)[0] - px
            assert x0 <= px - hw_px and px + hw_px <= x1


def test_ember_motes_are_sparse_slow_periodic_and_never_drift_away():
    assert cm.EMBER_MOTE_COUNT == len(cm.ember_mote_params()) <= 18
    assert cm.EMBER_MOTE_COUNT >= 6
    sources = cm.ember_sources()
    for i, p in enumerate(cm.ember_mote_params()):
        assert p["period_s"] * 1.0 > 0 and p["span_m"] <= 0.45
        sx, sy, sz = p["source"]
        assert (sx, sy, sz) in sources
        for t in (0.0, 3.1, 12.0, 600.0, 36000.0):  # long renders and late start_s
            x, y, z, s = cm.ember_mote_state(i, t)
            assert 0.0 <= s <= 1.0
            assert math.dist((x, y, z), (sx, sy, sz)) <= 0.45 + cm.EMBER_MOTE_SWAY_M + 0.1
            px, py = _project(x, y, z)
            assert not _hits_glass(px, py)
        # periodic and deterministic: the same phase repeats, hidden at the wrap
        assert cm.ember_mote_state(i, 5.0) == cm.ember_mote_state(i, 5.0)
        a, b = cm.ember_mote_state(i, 5.0), cm.ember_mote_state(i, 5.0 + p["period_s"])
        assert a == pytest.approx(b)
        assert cm.ember_mote_state(i, -p["offset_s"])[3] == pytest.approx(0.0, abs=1e-9)
        # slow: finite-difference speed stays under 0.2 m/s inside a cycle
        dt, t0 = 0.05, 0.37
        u, v = cm.ember_mote_state(i, t0), cm.ember_mote_state(i, t0 + dt)
        assert math.dist(u[:3], v[:3]) / dt <= 0.2


def test_glass_floor_is_dim_nonblack_green_phosphor():
    from sets import crt_glass

    r, g, b = cm.GLASS_FLOOR_RGB
    assert cm.GLASS_FLOOR_RGB == (0.0015, 0.013, 0.004)
    assert g > r and g > b and min(cm.GLASS_FLOOR_RGB) > 0.0
    assert not hasattr(cm, "GLASS_FLOOR_STRENGTH")
    assert 0.0 < max(cm.GLASS_FLOOR_RGB) * crt_glass.GLASS_STRENGTH_FLOOR <= 0.05


def test_brass_rim_strips_ring_the_3d_screen_and_only_on_the_mechanicus_set():
    assert cm.BRASS_RIM_SETS == ("reliquary_mechanicus_v1",)
    rim = {s["name"]: s for s in cm.brass_rim_lights()}
    assert set(rim) == {"top", "bottom", "left", "right"}
    assert len({s["index"] for s in rim.values()}) == 4
    assert min(s["index"] for s in rim.values()) >= cm.BRASS_RIM_INDEX_BASE
    assert rim["top"]["pos"][2] > rim["bottom"]["pos"][2]
    assert rim["right"]["pos"][0] > rim["left"]["pos"][0]
    assert all(s["energy_w"] > 0 for s in rim.values())
    # diffuse stays far below specular so the strips read as reflections, never as flat fill
    assert cm.BRASS_RIM_DIFFUSE < 0.1 * cm.BRASS_RIM_SPECULAR


def test_mechanicus_grade_is_pinned_and_leaves_reliquary_v1_alone():
    mech = "reliquary_mechanicus_v1"
    assert mech == cm.MECHANICUS_SET
    assert [cm.layer_lift(mech, n) for n in LAYERS] == [1.15, 1.1, 1.02, 1.05]
    assert [cm.layer_lift("reliquary_v1", n) for n in LAYERS] == [1.5, 1.3, 1.12, 1.18]
    assert cm.host_light_boost(mech) == {"ferrum": (11.0, 4.0, 0.03), "nine": (12.0, 9.0, 0.08)}
    assert cm.host_light_boost("reliquary_v1") == {
        "ferrum": (24.0, 6.0, 0.03),
        "nine": (6.0, 3.0, 0.08),
    }
    assert cm.BRASS_RIM_ENERGY_W == {"top": 14.0, "bottom": 9.0, "left": 7.0, "right": 3.0}
    assert cm.BRASS_FILL_ENERGY_W == 44.0
    assert cm.FUNNEL_FILL_ENERGY_W == 150.0
    assert cm.MECHANICUS_FUNNEL_METALLIC == 0.3
    assert cm.BRASS_FILL_POS[1] < 0  # in front of the screen, so its front faces mirror it
    assert cm.MECHANICUS_CANDLE_LIGHT_W == 36.0
    assert cm.MECHANICUS_FLAME_STRENGTH == 2.2
    assert cm.MECHANICUS_VOLUME_DENSITY == 0.01
    assert cm.MECHANICUS_TUBE_FILAMENT_STRENGTH == 3.0
