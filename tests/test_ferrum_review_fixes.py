"""RED: regression tests for review findings on PR #14 head 8765a7c.

Each test pins one corrected behaviour from the independent review. Under
pytest there is no bpy, so the production helpers are exercised with doubles
that record keyframes and with an injectable object registry.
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


class Recorder:
    def __init__(self):
        self.keys: list[tuple[str, int]] = []

    def keyframe_insert(self, data_path: str, *, frame: int, **_kw):
        self.keys.append((data_path, frame))


class FakeBone(Recorder):
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.location = (0.0, 0.0, 0.0)
        self.rotation_mode = "XYZ"


class FakeRoot(Recorder, dict):
    """Dict-backed fake root: production bake path, no test-only branch."""

    def __init__(self, bones: dict[str, FakeBone], children=()):
        dict.__init__(self)
        Recorder.__init__(self)
        self.bones = bones
        self.children = list(children)
        self["ferrum_variant"] = "staff"
        self["ferrum_armature"] = "__none__"  # no bpy: pose path cannot resolve
        self["ferrum_overlay_names"] = []


class FakeMesh:
    def __init__(self):
        self.materials: list = []


class FakeOverlay(Recorder):
    def __init__(self, name: str, channel: str):
        super().__init__()
        self.name = name
        self.channel = channel
        self.hidden: list[bool] = []
        self.data = FakeMesh()

    def get(self, key: str, default=None):
        return self.channel if key == "ferrum_emission_channel" else default

    @property
    def hide_render(self):
        return bool(self.hidden and self.hidden[-1])

    @hide_render.setter
    def hide_render(self, value):
        self.hidden.append(bool(value))


def test_head_overlays_and_lower_servo_are_parented_to_their_moving_bone():
    """Review #1: overlays inside the head follow head_tilt."""
    from rigs import ferrum

    for name, variant in (
        ("ferrum_rig_staff.json", "staff"),
        ("ferrum_rig_nostaff.json", "nostaff"),
    ):
        layout = ferrum.plan_layout(_rig(name), variant=variant)
        parents = {bone.name: bone.parent for bone in layout.bones}
        assert parents["grille"] == "head", (variant, parents)
        assert parents["monocle_iris"] == "head", (variant, parents)
        assert parents["monocle_lid"] == "head", (variant, parents)
        assert parents["servo_lower"] == "servo_upper", (variant, parents)
        if variant == "staff":
            assert parents["staff"] is None


def test_lift_uses_world_up_axis_of_a_card_plane_bone():
    """Review #2: staff_lift is vertical, not camera depth."""
    from rigs import ferrum

    assert ferrum._lift_location(0.018) == (0.0, 0.018, 0.0)


def test_head_lift_keys_body_bone_and_hem_from_bake():
    """Review #3: speech accents move the rig, not just an orphan property."""
    from rigs import ferrum

    bones = {"body": FakeBone("body"), "head": FakeBone("head")}
    root = FakeRoot(bones)
    ferrum.bake(root, {"head_lift": [(10, 1.0)]}, start_frame=10)
    assert bones["body"].location[1] < 0.0, bones["body"].location
    assert ("location", 1) in bones["body"].keys
    assert root["ferrum_body_hem"] < 0.0


def test_lid_close_hides_iris_not_lid(monkeypatch):
    """Review #4: closed lid covers the iris; the lid card stays visible."""
    from rigs import ferrum

    iris = FakeOverlay("iris", "monocle_iris")
    lid = FakeOverlay("lid", "monocle_lid")
    root = FakeRoot({})
    root["ferrum_overlay_names"] = ["iris", "lid"]
    monkeypatch.setattr(ferrum, "_bpy_objects", lambda: {"iris": iris, "lid": lid})
    ferrum._key_emission(root, "monocle_lid", [(1, 1.0)])
    assert iris.hidden == [True]
    assert lid.hidden == []


def test_overlay_names_are_scoped_to_one_actor():
    """Review nit: a second Ferrum actor must not leak into this bake."""
    from rigs import ferrum

    actor = FakeRoot({})
    actor["ferrum_overlay_names"] = ["own_iris"]
    assert ferrum._overlay_names(actor) == ["own_iris"]


def test_baked_keyframes_use_constant_interpolation():
    """Review nit: sample-and-hold means no Bezier overshoot past clamps."""
    from rigs import ferrum

    curve = ferrum._SimpleCurve()
    key = ferrum._SimpleKey()
    curve.keyframe_points = [key]
    ferrum._set_interpolation(curve, "CONSTANT")
    assert key.interpolation == "CONSTANT"


def test_emission_color_is_explicit_amber():
    """Review nit: amber glow must be explicit, not a material default."""
    from rigs import ferrum

    assert ferrum.EMISSION_COLOR == (1.0, 0.45, 0.05, 1.0)


def test_monocle_lid_scale_is_concentric_not_top_edge_squash(monkeypatch):
    """Blink fix: a half-open lid must not compress a second eye from the top edge.

    The lid shrinks uniformly about the glass (X and Z together, never Z alone), the
    grille's bottom-up fill channel is untouched.
    """
    from rigs import ferrum

    lid = FakeOverlay("lid", "monocle_lid")
    grille = FakeOverlay("grille", "grille")
    root = FakeRoot({})
    root["ferrum_overlay_names"] = ["lid", "grille"]
    monkeypatch.setattr(ferrum, "_bpy_objects", lambda: {"lid": lid, "grille": grille})
    ferrum._key_overlay_scale(root, "monocle_lid", [(1, 0.5), (2, 1.0)])
    ferrum._key_overlay_scale(root, "grille", [(1, 0.5)])
    sx, sy, sz = lid.scale
    assert sx == sz and sy == 1.0 and sx == 1.0  # last key: fully closed lid -> 1.0
    assert grille.scale == (1.0, 1.0, 0.5)
