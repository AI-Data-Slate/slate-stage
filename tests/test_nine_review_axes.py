"""RED regressions for Nine review round 1: geometry frame, axes, masks."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _rig():
    return json.loads((FIXTURES / "rig_R045.json").read_text(encoding="utf-8"))


def test_card_world_point_uses_feet_origin_for_hinge():
    from slate_stage.rigs.nine_layout import card_world_point

    rig = _rig()
    feet = rig["points"]["feet"]
    hinge = rig["points"]["jaw_hinge"]
    size = tuple(rig.get("image_size", (887, 1909)))
    x, z = card_world_point(hinge, feet, 1.8, size)
    width = 1.8 * size[0] / size[1]
    assert math.isclose(x, (hinge[0] - feet[0]) / 100 * width, abs_tol=1e-9)
    assert math.isclose(z, (feet[1] - hinge[1]) / 100 * 1.8, abs_tol=1e-9)
    assert z < 0  # hinge is above the feet, not a metre above the frame


def test_bake_rotates_cards_in_plane_about_world_y(monkeypatch):
    from rigs import nine

    seen = {}

    class FakeBone:
        rotation_euler = type("Euler", (), {"x": 0.0, "z": 0.0})()
        rotation_mode = "XYZ"

        def keyframe_insert(self, data_path, frame):
            seen.setdefault("bone_axis", self.rotation_euler)

    class FakePose:
        bones = {"jaw": FakeBone()}

    class FakeArm:
        pose = FakePose()

    class FakeEuler:
        def __init__(self):
            self.x = self.y = self.z = 0.0

    class FakeRoot:
        animation_data = None
        rotation_euler = FakeEuler()
        location = type("Loc", (), {"z": 0.0})()
        scale = (1.0, 1.0, 1.0)

        def get(self, key, default=None):
            return {
                "nine_rig": {"gain": 8.0},
                "nine_parts": {"armature": "arm", "jaw": "jaw", "scroll": "scroll"},
            }.get(key, default)

        def keyframe_insert(self, data_path, frame):
            pass

    class FakeCard:
        def __init__(self):
            self.rotation_euler = FakeEuler()
            self.location = type("Loc", (), {"z": 0.0})()
            self.scale = (1.0, 1.0, 1.0)

        def get(self, key, default=None):
            return default

        def keyframe_insert(self, data_path, frame):
            pass

    jaw = FakeCard()
    scroll = FakeCard()
    objects = {"arm": FakeArm(), "jaw": jaw, "scroll": scroll}
    monkeypatch.setattr(nine, "HAS_BPY", True)
    bpy_stub = type("Bpy", (), {"data": type("Data", (), {"objects": objects})()})()
    monkeypatch.setattr(nine, "bpy", bpy_stub)
    plan = {"tilt": [(10, 4.0)], "jaw": [(10, 1.0)]}
    nine.bake(FakeRoot(), plan, start_frame=10)
    assert seen["bone_axis"].x != 0.0  # local X is the in-plane bone axis
    assert scroll.rotation_euler.y != 0.0  # card-plane sway
    assert scroll.rotation_euler is not seen["bone_axis"]  # independent cards
    assert jaw.rotation_euler.y == 0.0  # driven by the bone, not double-rotated


def test_static_skull_mask_removes_scroll_band(tmp_path):
    from rigs.nine import skull_masked_png

    rig = _rig()
    size = (100, 200)
    src = tmp_path / "R045.png"
    Image.new("RGBA", size, (200, 100, 50, 255)).save(src)
    masked = skull_masked_png(src, rig, tmp_path / "masked.png", size)
    with Image.open(masked) as im:
        waist = round(rig["levels"]["waist"] / 100 * size[1])
        assert im.getpixel((50, waist + 8))[3] == 0  # scroll band omitted
        assert im.getpixel((5, waist + 8))[3] == 0
        assert im.getpixel((5, 20))[3] == 255  # skull crown stays


def test_jaw_card_mask_cuts_rectangle_corners(tmp_path):
    from rigs.nine import jaw_masked_png

    rig = _rig()
    size = (100, 200)
    src = tmp_path / "R045.png"
    Image.new("RGBA", size, (200, 100, 50, 255)).save(src)
    masked = jaw_masked_png(src, rig, tmp_path / "jaw.png", size)
    with Image.open(masked) as im:
        region = rig["regions"]["jaw"]
        cx = round(region["c"][0] / 100 * size[0])
        cy = round(region["c"][1] / 100 * size[1])
        x0 = round((region["c"][0] - region["r"][0]) / 100 * size[0])
        y0 = round((region["c"][1] - region["r"][1]) / 100 * size[1])
        assert im.getpixel((cx, cy))[3] == 255
        # Bounding-rectangle corner outside ellipse is transparent.
        assert im.getpixel((x0, y0))[3] == 0
