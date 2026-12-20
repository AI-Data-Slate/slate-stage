"""MK3_WATCH listening-view geometry (EP16 chapel-link v6 + owner's scroll-mount correction)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from slate_stage.rigs import nine_watch_layout as wl
from slate_stage.sets import reliquary_math as rm

META = {
    "view": "MK3_WATCH",
    "donor": wl.R045_DONOR_SHA,
    "origin": [478.0, 553.0],
    "optic": [401, 605],
    "seal": [249, 399],
    "slats": [211, 582],
    "layers": {
        "head": {"hinge": None, "xy": [26, 3]},
        "far_claw": {"hinge": [211, 1023], "xy": [3, 764]},
        "near_claw": {"hinge": [859, 931], "xy": [661, 901]},
        "paper": {"hinge": [440.0, 862.0], "xy": [-123, 0]},
    },
}
SIZES = {"head": (856, 1047), "far_claw": (250, 317), "near_claw": (223, 332), "paper": (247, 999)}


def test_layout_cards_and_draw_order():
    cards = wl.layout(META, SIZES)
    assert tuple(cards) == ("head", "far_claw", "near_claw", "paper")
    assert wl.DRAW_ORDER == ("paper", "head", "far_claw", "near_claw")
    # paper rearmost (largest +Y depth), claws nearest the camera
    depth = {n: c.depth_m for n, c in cards.items()}
    assert depth["paper"] > depth["head"] > depth["far_claw"] > depth["near_claw"]


def test_paper_mount_is_cranial_midline_not_the_old_hinge():
    cards = wl.layout(META, SIZES)
    paper = cards["paper"]
    # the v6 ``paper.hinge`` (440, 862) is never the 3D mount
    assert paper.pivot_px != (440.0, 862.0)
    ox, oy = META["origin"]
    assert paper.pivot_px == (ox + wl.PAPER_SOCKET[0], oy + wl.PAPER_SOCKET[1])
    # v7 socket (0, 0.185, -0.080): zero lateral offset on the skull midline, 185 px low
    assert wl.PAPER_SOCKET_HEAD == (0.0, 0.185, -0.080)
    assert wl.PAPER_LATERAL_PX == 0.0
    # projected through the 30 deg counter-view: 40 px aft, 185 px down (scroll-v7 test_mount7)
    assert pytest.approx((40.0, 185.0)) == wl.PAPER_SOCKET
    assert paper.pivot_pct[1] == 0.0  # the sheet hangs from its top edge, vertically


def test_wrong_view_donor_or_mirror_fail_closed():
    bad = copy.deepcopy(META)
    bad["view"] = "L045"
    with pytest.raises(ValueError, match="Left angle"):
        wl.layout(bad, SIZES)
    bad = copy.deepcopy(META)
    bad["donor"] = "0" * 64
    with pytest.raises(ValueError, match="source painting"):
        wl.layout(bad, SIZES)
    bad = copy.deepcopy(META)
    bad["seal"] = [450, 399]
    with pytest.raises(ValueError, match="handedness"):
        wl.layout(bad, SIZES)


def test_claws_trail_the_skull_and_never_speech():
    assert wl.claw_settle("far_claw", 0.0, 0.0) == 0.0
    assert wl.claw_settle("near_claw", 4.0, 0.0) == pytest.approx(-0.72 * 4.0)
    assert wl.CLAW_LAG["far_claw"] < wl.CLAW_LAG["near_claw"]


def test_cog_feed_listener_marks_populated_and_ordered():
    marks = rm.host_cast_marks_for("cog_feed")
    assert set(marks) == {"nine", "ferrum"}
    assert marks["nine"]["rig_variant"] == "watch"
    assert marks["ferrum"]["rig_variant"] == "nostaff"
    assert marks["nine"]["position"][2] > marks["ferrum"]["position"][2]  # IX above Ferrum
    assert marks["nine"]["scale"] < marks["ferrum"]["scale"]  # IX smaller than Ferrum
    # other cameras keep their calibrated marks
    assert rm.host_cast_marks_for("cog_wide") == rm.cast_marks_for("cog_wide")


def test_paper_card_scale_matches_the_shared_frame():
    assert wl.paper_height_m(SIZES["paper"]) == pytest.approx(999 * wl.MPP)
    assert wl.paper_height_m(SIZES["head"]) == pytest.approx(1047 * wl.MPP)


def test_v7_binding_must_name_the_midline_socket():
    ok = copy.deepcopy(META)
    ok["parchment"] = {"socket": [0.0, 0.185, -0.08]}
    wl.layout(ok, SIZES)
    bad = copy.deepcopy(META)
    bad["parchment"] = {"socket": [0.08, 0.185, -0.08]}  # lateral = temple mount
    with pytest.raises(ValueError, match="midline"):
        wl.layout(bad, SIZES)


def test_speaking_nine_fails_closed():
    wl.check_not_speaking(0.0)
    with pytest.raises(ValueError, match="IX speaking"):
        wl.check_not_speaking(0.4)


def test_sheet_clears_both_pincers_at_rest():
    import json

    from slate_stage.rigs import nine_watch_clearance as clr

    art = Path(__file__).resolve().parents[1] / "cache" / "rig_art" / "skull_mk3"
    if not (art / "paper.png").exists():
        pytest.skip("staged watch art (cache/rig_art/skull_mk3) not present")
    meta = json.loads((art / "angles.json").read_text(encoding="utf-8"))
    res = clr.measure_rest(meta, art)
    assert res.overlap_frames == 0
    assert res.min_gap_px >= 12  # v7 LINK gate
    assert res.pin_alpha_min > 245  # mount hidden inside the opaque skull
    assert res.min_underlap_px > 0


def test_cog_feed_listeners_inside_the_5pct_safe_box_and_apart():
    from slate_stage.qa import geometry as geo
    from slate_stage.schema import Scene

    marks = rm.host_cast_marks_for("cog_feed")
    scene = Scene.model_validate(
        {
            "meta": {"fps": 24, "resolution": [1920, 1080], "aspect": "16:9"},
            "cast": [
                {"id": "nine", "rig_ref": "skull_mk3", "setup_id": "cog_feed", "facing": "right"},
                {"id": "ferrum", "rig_ref": "adept_v3", "setup_id": "cog_feed", "facing": "left"},
            ],
            "setups": [
                {
                    "id": "cog_feed",
                    "set_ref": "reliquary_mechanicus_v1",
                    "camera_pos": [0.0, -8.0, 1.35],
                    "camera_rotation": [90.0, 0.0, 0.0],
                    "camera_lens_mm": 80.0,
                    "camera_shift": [-0.09166666666666666, 0.04375],
                    "framing": "medium",
                    "cast_marks": marks,
                }
            ],
            "beats": [],
            "fx": [],
            "audio": {"stems": [], "cues_ref": "set_reliquary/cues.json"},
        }
    )
    boxes = {b.label: b for b in geo.actor_boxes(scene, 1920, 1080)}
    for b in boxes.values():  # zero clipping inside the 5 % safe box
        assert b.x0 >= 96 and b.x1 <= 1824 and b.y0 >= 54 and b.y1 <= 1026, b
    assert boxes["nine"].y1 <= boxes["ferrum"].y0 + 5  # IX sits above Ferrum, no real overlap


def _fixture_art(tmp_path, near_xy):
    """Opaque rectangles in the layer frame of ``META``: a gate-machinery fixture, not real art."""
    from PIL import Image

    meta = copy.deepcopy(META)
    meta["layers"]["near_claw"]["xy"] = list(near_xy)
    for name, size in SIZES.items():
        Image.new("RGBA", size, (200, 160, 80, 255)).save(tmp_path / f"{name}.png")
    return meta


def test_clearance_gate_passes_when_the_claws_are_clear(tmp_path):
    from slate_stage.rigs import nine_watch_clearance as clr

    res = clr.measure_rest(_fixture_art(tmp_path, (800, 901)), tmp_path, frames=20)
    assert res.overlap_frames == 0
    assert res.min_gap_px >= 12
    assert res.pin_alpha_min == 255  # pin row sits inside the (opaque) head rectangle
    assert res.min_underlap_px > 0


def test_clearance_gate_catches_a_claw_on_the_sheet(tmp_path):
    from slate_stage.rigs import nine_watch_clearance as clr

    res = clr.measure_rest(_fixture_art(tmp_path, (470, 901)), tmp_path, frames=20)
    assert res.overlap_frames > 0
    assert res.min_gap_px == 0
