"""Regression tests for round-2 independent review findings on PR #14."""

from __future__ import annotations

import json
import sys
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))
FIXTURES = WORKTREE / "tests" / "fixtures"


def _rig(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_staff_card_covers_butt_and_full_shaft():
    """The moving staff card must include the butt pivot and shaft, not just the hand."""
    from slate_stage.rigs.ferrum_layout import plan_layout

    rig = _rig("ferrum_rig_staff.json")
    layout = plan_layout(rig, "staff")
    staff = layout.card("staff")
    butt_x, butt_y = rig["points"]["staff_butt"]
    assert staff.crop[1] <= 40.0
    assert staff.crop[3] >= 95.0
    assert staff.crop[0] <= butt_x <= staff.crop[2]
    assert staff.crop[1] <= butt_y <= staff.crop[3]


def test_grille_pivot_is_bottom_slat_and_lid_pivot_is_top():
    """Bottom-up grille fill and downward lid closure need matching pivots."""
    from slate_stage.rigs.ferrum_layout import plan_layout

    rig = _rig("ferrum_rig_staff.json")
    layout = plan_layout(rig, "staff")
    x0, y0, x1, y1 = rig["boxes"]["grille"]
    assert layout.pivots["grille"] == ((x0 + x1) / 2, y1)
    monocle_y = rig["points"]["monocle"][1]
    assert layout.pivots["monocle_lid"][1] < monocle_y


def test_bake_scales_staff_lift_by_character_height():
    """staff_lift is a 0..0.018 height fraction, not a metre value."""
    from rigs import ferrum

    recorded: list[tuple[str, int, tuple[float, float, float]]] = []

    class Bone:
        rotation_mode = "XYZ"
        rotation_euler = (0.0, 0.0, 0.0)
        location = (0.0, 0.0, 0.0)

        def keyframe_insert(self, data_path, *, frame):
            recorded.append((data_path, frame, tuple(self.location)))

    class Root(dict):
        bones = {"staff": Bone()}
        ferrum_armature = None
        ferrum_variant = "staff"
        ferrum_height_m = 2.2
        ferrum_overlay_names = []

        def keyframe_insert(self, data_path, *, frame):
            pass

    root = Root()
    ferrum.bake(
        root,
        {"staff_lift": [(10, 0.018)]},
        start_frame=10,
    )
    assert recorded
    assert abs(recorded[-1][2][1] - 0.018 * 2.2) < 1e-9
