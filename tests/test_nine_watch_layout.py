"""MK3_WATCH listening-view geometry (EP16 chapel-link v6 + owner's scroll-mount correction)."""

from __future__ import annotations

import copy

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
    assert wl.PAPER_SOCKET[0] > 0  # slightly aft of the anchor, on the skull midline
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
