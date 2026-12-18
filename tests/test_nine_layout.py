"""RED tests for the pure-Python Nine R045 layout planner.

No bpy import: these define the geometry contract for jaw/scroll/optic cards,
hinge pivots and channel clamps before any implementation exists.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def rig():
    return json.loads((FIXTURES / "rig_R045.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def views():
    return json.loads((FIXTURES / "views_R045.json").read_text(encoding="utf-8"))


def test_hinge_and_jaw_pivots_are_inside_image(rig):
    from slate_stage.rigs.nine_layout import layout_for_rig

    layout = layout_for_rig(rig)
    # Rig percent coordinates are 0..100, not 0..image_width.
    for name in ("jaw_hinge", "jaw", "feet", "optic"):
        x, y = layout.points[name]
        assert 0 < x < 100 and 0 < y < 100, name
    assert layout.points["jaw_hinge"] == pytest.approx((34.6245, 41.729))


def test_jaw_card_uv_crop_stays_above_scroll_clip_line(rig):
    from slate_stage.rigs.nine_layout import layout_for_rig

    layout = layout_for_rig(rig)
    jaw = layout.jaw_card
    # The scroll starts at the waist (51.03 %). jaw_under ends at 53.4 % but
    # the baked scroll is behind the skull: never include pixels below waist.
    assert jaw.uv_crop[3] <= rig["levels"]["waist"]
    assert jaw.uv_crop[3] < layout.scroll_card.uv_crop[2]
    assert jaw.pivot_pct == tuple(rig["points"]["jaw_hinge"])
    assert 0.0 <= jaw.feather_pct <= 2.0


def test_scroll_card_covers_waist_to_hem_and_pivot_is_feet(rig):
    from slate_stage.rigs.nine_layout import layout_for_rig

    layout = layout_for_rig(rig)
    scroll = layout.scroll_card
    assert scroll.uv_crop == pytest.approx(
        (0.0, rig["levels"]["waist"], 100.0, rig["levels"]["hem"])
    )
    assert scroll.pivot_pct == pytest.approx(tuple(rig["points"]["feet"]))


def test_emission_quads_come_from_manifest_polygons(rig):
    from slate_stage.rigs.manifest import load_manifest
    from slate_stage.rigs.nine_layout import emission_quads, layout_for_rig
    from slate_stage.rigs.paths import manifest_path

    manifest = load_manifest(manifest_path("skull_mk3"))
    layout = layout_for_rig(rig)
    quads = emission_quads(layout, manifest)
    assert [quad.name for quad in quads] == ["optic", "cranium_candle"]
    assert all(emitter.channel is None for emitter in manifest.emitters)
    assert [tuple(p) for p in quads[0].polygon] == [tuple(p) for p in manifest.emitters[0].polygon]
    # Optic quad is centred on the rig optic point.
    cx = sum(x for x, _ in quads[0].polygon) / 4
    cy = sum(y for _, y in quads[0].polygon) / 4
    assert (cx, cy) == pytest.approx(rig["points"]["optic"], abs=0.01)


def test_channel_clamps_and_push_never_mirrors(rig):
    from slate_stage.rigs.nine_layout import clamp_channel, push_scale

    assert clamp_channel("jaw", -1) == 0.0
    assert clamp_channel("jaw", 4) == 1.0
    assert clamp_channel("optic", 0.5) == 0.5
    assert clamp_channel("tilt", -99) == -5.0
    assert clamp_channel("tilt", 99) == 5.0
    assert clamp_channel("push", -3) == 1.0
    assert push_scale(1.0) == pytest.approx(1.0)
    assert push_scale(1.05) == pytest.approx(1.05)
    assert push_scale(99) == pytest.approx(1.05)
    assert push_scale(99) > 0.0


def test_jaw_angle_mapping_matches_warp_gain(rig):
    from slate_stage.rigs.nine_layout import jaw_angle_deg

    gain = rig["deformers"][0]["gain"]
    assert jaw_angle_deg(0.0, gain) == 0.0
    assert jaw_angle_deg(1.0, gain) == pytest.approx(gain)
    assert jaw_angle_deg(0.5, gain) == pytest.approx(gain / 2)


def test_scroll_sway_is_lagged_and_bounded(rig):
    from slate_stage.rigs.nine_layout import scroll_sway_deg

    samples = [scroll_sway_deg(0.0, 0.0), scroll_sway_deg(0.0, 1.0)]
    assert samples[0] == 0.0
    assert 0 < samples[1] <= 1.2
    assert scroll_sway_deg(5.0, -5.0) == pytest.approx(-scroll_sway_deg(-5.0, 5.0))


def test_views_height_and_bone_readability(rig, views):
    from slate_stage.rigs.nine_layout import bone_height_px, layout_for_rig

    view = views["R045"]
    layout = layout_for_rig(rig)
    assert layout.image_size == tuple(view["size"])
    assert bone_height_px(view) == pytest.approx(view["body"] * 0.45 / 100 * view["size"][1])
    assert bone_height_px(view) > 170
