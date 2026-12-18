"""RED: Ferrum Blender rig module contract.

Under pytest there is no bpy, so these tests exercise the pure seam the module
exposes (``plan_layout``/``channel_plan`` re-exports, CHANNELS, bake frame
mapping against a minimal fake root). The real armature/card construction is
verified by the headless Blender render acceptance step.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))
FIXTURES = WORKTREE / "tests" / "fixtures"


def _rig(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeBone:
    def __init__(self, name: str):
        self.name = name
        self.keys: list[tuple[str, int]] = []
        self.rotation_euler = (0.0, 0.0, 0.0)

    def keyframe_insert(self, data_path: str, frame: int):
        self.keys.append((data_path, frame))


class FakeRoot:
    """Only what ``bake`` needs from the rig root object."""

    def __init__(self, bones: dict[str, FakeBone]):
        self.bones = bones
        self.keys: list[tuple[str, int]] = []
        self.custom: dict[str, list[tuple[int, float]]] = {}

    def keyframe_insert(self, data_path: str, frame: int):
        self.keys.append((data_path, frame))

    def __setitem__(self, key: str, value):
        self.custom[key] = value


def test_ferrum_module_contract_and_channels():
    from rigs import ferrum

    assert ferrum.CHANNELS == (
        "grille",
        "grille_b0",
        "grille_b1",
        "grille_b2",
        "grille_b3",
        "head_lift",
        "staff_tip",
        "staff_lift",
        "monocle_iris",
        "monocle_lid",
        "servo_a",
        "servo_b",
        "head_tilt",
    )
    assert callable(ferrum.build)
    assert callable(ferrum.bake)
    # Pure planner helpers are re-exported for tests and Blender-side reuse.
    assert callable(ferrum.plan_layout)
    assert callable(ferrum.channel_plan)


def test_build_uses_planner_pivots_for_every_card():
    """Each moving card has a pivot inside the approved cut-out."""
    from rigs import ferrum

    for name, variant in (
        ("ferrum_rig_staff.json", "staff"),
        ("ferrum_rig_nostaff.json", "nostaff"),
    ):
        layout = ferrum.plan_layout(_rig(name), variant=variant)
        assert all(card.pivot_name in layout.pivots for card in layout.cards)
        assert all(0 <= x <= 100 and 0 <= y <= 100 for x, y in layout.pivots.values())
        if variant == "nostaff":
            assert "staff" not in layout.pivots
            assert all(card.name != "staff" for card in layout.cards)


def test_bake_maps_video_frames_and_clamps_extreme_values():
    """Keys land at video_frame - start + 1; clamps hold at STYLE_GUIDE limits."""
    from rigs import ferrum

    bones = {name: FakeBone(name) for name in ("head", "staff", "servo_upper", "servo_lower")}
    root = FakeRoot(bones)
    ferrum.bake(
        root,
        {"head_tilt": [(10, 999.0)], "staff_tip": [(10, -999.0)]},
        start_frame=10,
    )
    assert all(frame == 1 for _, frame in bones["head"].keys)
    assert all(frame == 1 for _, frame in bones["staff"].keys)
    plan = ferrum.channel_plan(
        ferrum.plan_layout(_rig("ferrum_rig_staff.json")),
        {"head_tilt": 999.0, "staff_tip": -999.0},
    )
    assert plan["head_tilt"] == 5.0
    assert plan["staff_tip"] == -1.2


def test_bake_emission_and_overlay_channels_are_keyed():
    """grille/iris/lid produce keys rather than drivers or no-op."""
    from rigs import ferrum

    root = FakeRoot({"head": FakeBone("head")})
    ferrum.bake(
        root,
        {
            "grille": [(10, 0.0), (11, 1.0)],
            "monocle_iris": [(10, 0.7)],
            "monocle_lid": [(10, 1.0)],
        },
        start_frame=10,
    )
    assert any(frame == 1 for _, frame in root.keys)
    assert any(frame == 2 for _, frame in root.keys)
    assert "ferrum_grille" in root.custom
    assert "ferrum_monocle_iris" in root.custom
    assert "ferrum_monocle_lid" in root.custom


def test_bake_nostaff_ignores_staff_channels():
    """Even if a performance artifact carries staff keys, nostaff has no staff."""
    from rigs import ferrum

    root = FakeRoot({"head": FakeBone("head")})
    ferrum.bake(
        root,
        {"staff_tip": [(10, 1.0)], "grille": [(10, 0.5)]},
        start_frame=10,
        variant="nostaff",
    )
    assert "staff" not in root.bones
    assert "ferrum_staff_tip" not in root.custom
