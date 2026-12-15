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


class _Sock:
    def __init__(self, links=None):
        self.default_value = 1.0
        self.links = links or []
        self.keyed: list[tuple[int, float]] = []

    def keyframe_insert(self, data_path, frame):
        self.keyed.append((frame, self.default_value))


class _Link:
    def __init__(self, from_socket):
        self.from_socket = from_socket


class _Node:
    def __init__(self, inputs):
        self.inputs = inputs
        self.outputs = [_Sock()]
        self.name = ""
        self.operation = ""


class _Nodes(dict):
    def new(self, kind):
        node = _Node({0: _Sock(), 1: _Sock()})
        self["__new__"] = node
        return node

    def get(self, key, default=None):
        if key == "Shutter opacity":
            node = dict.get(self, "__new__")
            return node if node is not None and node.name == key else default
        return dict.get(self, key, default)


class _Links:
    def __init__(self):
        self.made = []

    def new(self, a, b):
        self.made.append((a, b))


def _lid_material():
    texture_alpha = _Sock()
    principled = _Node({"Alpha": _Sock([_Link(texture_alpha)])})
    nodes = _Nodes()
    nodes["Principled BSDF"] = principled

    class Tree:
        pass

    tree = Tree()
    tree.nodes, tree.links = nodes, _Links()

    class Mat:
        use_nodes = True
        node_tree = tree

    return Mat(), nodes, tree.links, principled


def test_lid_shutter_is_open_at_build_time_before_any_bake():
    """Review: an unbaked lid (no performance) must not be a near-opaque shutter."""
    from rigs import ferrum

    mat, nodes, links, principled = _lid_material()
    factor = ferrum._shutter_factor(mat, ferrum._shutter_opacity(0.0))
    assert factor is not None and factor.inputs[1].default_value == 0.0
    assert len(links.made) == 2  # texture alpha -> factor -> Principled Alpha
    # idempotent: bake re-uses the same node instead of stacking a second multiplier
    assert ferrum._shutter_factor(mat, 1.0) is factor and len(links.made) == 2


def test_lid_shutter_without_linked_alpha_is_skipped_not_crashing():
    from rigs import ferrum

    mat, _nodes, _links, principled = _lid_material()
    principled.inputs["Alpha"].links = []
    assert ferrum._shutter_factor(mat, 0.0) is None


class _ScaleOverlay(FakeOverlay):
    def __init__(self, name, channel):
        super().__init__(name, channel)
        self.scale = (1.0, 1.0, 1.0)
        self.trace: dict[int, tuple] = {}
        self.location = (0.1, -0.0005, 0.2)

    def keyframe_insert(self, data_path, *, frame, **kw):
        if data_path == "scale":
            self.trace[frame] = self.scale


def test_half_blink_is_concentric_and_partially_opaque(monkeypatch):
    """Intermediate keys: scale strictly between open/closed, same centre, partial opacity."""
    from rigs import ferrum

    lid = _ScaleOverlay("lid", "monocle_lid")
    root = FakeRoot({})
    root["ferrum_overlay_names"] = ["lid"]
    monkeypatch.setattr(ferrum, "_bpy_objects", lambda: {"lid": lid})
    ferrum._key_overlay_scale(root, "monocle_lid", [(1, 0.0), (2, 0.5), (3, 1.0)])
    s0, s1, s2 = (lid.trace[f][0] for f in (1, 2, 3))
    assert s0 < s1 < s2
    assert all(t[0] == t[2] and t[1] == 1.0 for t in lid.trace.values())
    assert lid.location == (0.1, -0.0005, 0.2)  # centre untouched by scale keys
    assert 0.0 < ferrum._shutter_opacity(0.5) < 1.0
    assert ferrum._shutter_opacity(1.0) == 1.0 and ferrum._shutter_opacity(0.0) == 0.0
