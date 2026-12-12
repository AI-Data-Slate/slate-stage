"""RED: Ferrum pure-Python layout planner contract.

Tests are written before ``slate_stage.rigs.ferrum_layout`` exists. They pin the
behaviour the Blender layer needs: card rectangles/pivots/z-order from the
approved warp rig JSON, feathered overlaps covering each region, a nostaff
variant with no staff cards, and a channel->bone transform plan whose numbers
obey the SS-PERF clamps.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
FIXTURES = WORKTREE / "tests" / "fixtures"


@pytest.fixture(scope="module")
def staff_rig() -> dict:
    return json.loads((FIXTURES / "ferrum_rig_staff.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def nostaff_rig() -> dict:
    return json.loads((FIXTURES / "ferrum_rig_nostaff.json").read_text(encoding="utf-8"))


def test_staff_layout_exposes_required_cards(staff_rig):
    """Every moving part of the approved cut-out has a named card."""
    from slate_stage.rigs import ferrum_layout

    layout = ferrum_layout.plan_layout(staff_rig, variant="staff")
    names = {card.name for card in layout.cards}
    assert {
        "body",
        "head",
        "servo_upper",
        "servo_lower",
        "staff",
        "candle",
        "flame",
        "monocle_iris",
        "monocle_lid",
        "grille",
    } <= names
    assert layout.pivots["head"] == tuple(staff_rig["points"]["neck"])
    assert layout.pivots["staff"] == tuple(staff_rig["chains"]["staff_arm"][0])
    assert layout.pivots["servo_upper"] == tuple(staff_rig["points"]["servo_mount"])
    assert layout.pivots["servo_lower"] == tuple(staff_rig["points"]["servo_elbow"])


def test_nostaff_layout_has_no_staff_cards(nostaff_rig):
    """The nostaff variant must not expose staff cards or a staff bone."""
    from slate_stage.rigs import ferrum_layout

    layout = ferrum_layout.plan_layout(nostaff_rig, variant="nostaff")
    names = {card.name for card in layout.cards}
    assert not any(name.startswith("staff") for name in names)
    assert "staff" not in {bone.name for bone in layout.bones if hasattr(bone, "name")}
    assert "head" in names
    assert layout.pivots["head"] == tuple(nostaff_rig["points"]["neck"])


def test_region_cards_cover_their_rig_regions(staff_rig):
    """Head/candle/flame sub-rects include the source ellipse and overlap body."""
    from slate_stage.rigs import ferrum_layout

    layout = ferrum_layout.plan_layout(staff_rig, variant="staff")
    body = layout.card("body")
    assert body.crop == (0.0, 0.0, 100.0, 100.0)
    for region_name in ("head", "candle", "flame"):
        region = staff_rig["regions"][region_name]
        cx, cy = region["c"]
        rx, ry = region["r"]
        card = layout.card(region_name if region_name != "head" else "head")
        x0, y0, x1, y1 = card.crop
        assert x0 < cx - rx and x1 > cx + rx
        assert y0 < cy - ry and y1 > cy + ry
        # Feathered overlap: the card extends past the ellipse by at least 1%.
        assert x0 <= cx - rx - ferrum_layout.FEATHER_PCT
        assert y0 <= cy - ry - ferrum_layout.FEATHER_PCT
        # Overlap with the body card so seams stay hidden at rest.
        assert x0 < body.crop[2] and x1 > body.crop[0]


def test_grille_card_matches_manifest_box(staff_rig):
    """The emission mask card uses the rig's grille box, not a painted guess."""
    from slate_stage.rigs import ferrum_layout

    layout = ferrum_layout.plan_layout(staff_rig, variant="staff")
    grille = layout.card("grille")
    x0, y0, x1, y1 = staff_rig["boxes"]["grille"]
    assert grille.crop[0] <= x0 and grille.crop[2] >= x1
    assert grille.crop[1] <= y0 and grille.crop[3] >= y1
    assert grille.z_order > layout.card("body").z_order


def test_pivots_and_crops_stay_inside_image(staff_rig, nostaff_rig):
    """Every pivot and UV sub-rect is inside 0..100 for both variants."""
    from slate_stage.rigs import ferrum_layout

    for rig, variant in ((staff_rig, "staff"), (nostaff_rig, "nostaff")):
        layout = ferrum_layout.plan_layout(rig, variant=variant)
        for name, (x, y) in layout.pivots.items():
            assert 0 <= x <= 100, (variant, name, x)
            assert 0 <= y <= 100, (variant, name, y)
        for card in layout.cards:
            x0, y0, x1, y1 = card.crop
            assert 0 <= x0 < x1 <= 100, (variant, card.name)
            assert 0 <= y0 < y1 <= 100, (variant, card.name)


def test_channel_plan_clamps_to_ss_perf_limits(staff_rig):
    """Bone transforms stay inside STYLE_GUIDE §6 / channels.py clamps."""
    from slate_stage.perform.channels import (
        HEAD_TILT_MAX_DEG,
        SERVO_A_MAX_DEG,
        SERVO_B_MAX_DEG,
        STAFF_LIFT_MAX,
        STAFF_TIP_MAX_DEG,
    )
    from slate_stage.rigs import ferrum_layout

    layout = ferrum_layout.plan_layout(staff_rig, variant="staff")
    extreme = {
        "head_tilt": -999.0,
        "servo_a": 999.0,
        "servo_b": -999.0,
        "staff_tip": 999.0,
        "staff_lift": 999.0,
    }
    plan = ferrum_layout.channel_plan(layout, extreme)
    assert plan["head_tilt"] == pytest.approx(-HEAD_TILT_MAX_DEG)
    assert plan["servo_a"] == pytest.approx(SERVO_A_MAX_DEG)
    assert plan["servo_b"] == pytest.approx(-SERVO_B_MAX_DEG)
    assert plan["staff_tip"] == pytest.approx(STAFF_TIP_MAX_DEG)
    assert plan["staff_lift"] == pytest.approx(STAFF_LIFT_MAX)
    assert plan["monocle_iris"] == 0.7  # rest when the channel is absent


def test_channel_plan_rest_pose_is_identity(staff_rig):
    """All channels at rest leave cards at their authored crop/pivot."""
    from slate_stage.perform.channels import CHANNEL_SPECS
    from slate_stage.rigs import ferrum_layout

    layout = ferrum_layout.plan_layout(staff_rig, variant="staff")
    rest = {name: spec["rest"] for name, spec in CHANNEL_SPECS["ferrum"].items()}
    plan = ferrum_layout.channel_plan(layout, rest)
    assert plan["head_tilt"] == 0.0
    assert plan["staff_tip"] == 0.0
    assert plan["staff_lift"] == 0.0
    assert plan["grille"] == 0.0
    assert plan["monocle_iris"] == pytest.approx(0.7)


def test_breath_and_lean_use_body_hem(staff_rig):
    """Body breathing shifts the hem level, never the pivot of the head."""
    from slate_stage.rigs import ferrum_layout

    layout = ferrum_layout.plan_layout(staff_rig, variant="staff")
    assert layout.hem_level == pytest.approx(staff_rig["levels"]["hem"])
    assert layout.shoulder_level == pytest.approx(staff_rig["levels"]["shoulders"])
    plan = ferrum_layout.channel_plan(layout, {"head_lift": 1.0})
    assert plan["body_hem"] < 0.0  # lift shortens the visible hem
