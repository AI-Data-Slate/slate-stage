"""TDD RED regressions for Nine PR #15 round-2 independent review.

1. Mask pair reconstructs the source alpha at rest (no feather-loss band).
2. Clip lines jaw_front / jaw_under are honoured on the moving jaw card.
3. Layout retains clip sides so the mask code can consume them.
4. Jaw card is bone-parented to the armature (exportable skeleton binding).
5. Legacy optic keys leave the painted lights steady.
6. build() uses the declared R045 PNG variant, not the first manifest file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _rig():
    return json.loads((FIXTURES / "rig_R045.json").read_text(encoding="utf-8"))


def _composite_rest(masks, size):
    """Source-over compositing of stacked alpha cards (not `lighter`)."""
    from PIL import ImageChops

    alpha = Image.new("L", size, 0)
    for path in masks:
        layer = Image.open(path).convert("RGBA").getchannel("A")
        # out = a + layer*(1-a)
        remainder = ImageChops.invert(alpha)
        contribution = ImageChops.multiply(layer, remainder)
        shifted = ImageChops.add(alpha, contribution)
        alpha = shifted
    return alpha


def test_card_masks_reconstruct_source_alpha_at_rest(tmp_path):
    """Complementary feathered masks must not punch a hole in the rest pose."""
    from rigs.nine import jaw_masked_png, scroll_masked_png, skull_masked_png

    rig = _rig()
    size = (887, 1909)
    src = tmp_path / "R045.png"
    image = Image.new("RGBA", size, (200, 100, 50, 255))
    image.save(src)
    skull = skull_masked_png(src, rig, tmp_path / "skull.png", size)
    jaw = jaw_masked_png(src, rig, tmp_path / "jaw.png", size)
    scroll = scroll_masked_png(src, rig, tmp_path / "scroll.png", size)
    composed = _composite_rest((skull, jaw, scroll), size)
    with Image.open(src) as original:
        baseline = original.convert("RGBA").getchannel("A")
    from PIL import ImageChops

    delta = ImageChops.difference(composed, baseline)
    worst = delta.getextrema()[1]
    assert worst <= 2, f"rest alpha loses {worst}/255 somewhere"


def test_jaw_mask_honours_clip_line_sides(tmp_path):
    """Points beyond the excluded side of both clip lines must stay static."""
    from rigs.nine import jaw_masked_png

    rig = _rig()
    size = (887, 1909)
    src = tmp_path / "R045.png"
    Image.new("RGBA", size, (200, 100, 50, 255)).save(src)
    masked = jaw_masked_png(src, rig, tmp_path / "jaw.png", size)
    w, h = size

    def side_point(name, side):
        (ax, ay), (bx, by) = rig["lines"][name]
        # pick a point on the excluded side, inside the jaw ellipse
        from math import hypot

        nx, ny = -(by - ay) / hypot(bx - ax, by - ay), (bx - ax) / hypot(bx - ax, by - ay)
        cx, cy = rig["regions"]["jaw"]["c"]
        return (cx + nx * side * 8, cy + ny * side * 8)

    with Image.open(masked) as im:
        for name, side in rig["deformers"][0]["weight"]["clip"]:
            px, py = side_point(name, -side)
            x, y = round(px / 100 * w), round(py / 100 * h)
            assert 0 <= x < w and 0 <= y < h
            alpha = im.getpixel((x, y))[3]
            assert alpha <= 2, (name, x, y, alpha)


def test_layout_keeps_clip_line_sides():
    from slate_stage.rigs.nine_layout import layout_for_rig

    layout = layout_for_rig(_rig())
    assert layout.clip_lines == (("jaw_front", 1), ("jaw_under", -1))


def test_build_binds_jaw_card_to_jaw_bone():
    """The exported skeleton must actually skin the visible jaw card."""
    source = Path(__file__).resolve().parents[1] / "blender" / "rigs" / "nine.py"
    text = source.read_text(encoding="utf-8")
    assert "jaw.parent = arm" in text
    assert 'vertex_groups.new(name="jaw")' in text
    assert 'modifiers.new(name="NineJawSkin", type="ARMATURE")' in text


def test_bake_leaves_painted_lights_alone(monkeypatch):
    from types import SimpleNamespace

    from rigs import nine

    class Root(dict):
        location = SimpleNamespace(z=0)
        rotation_euler = SimpleNamespace(y=0)
        scale = (1, 1, 1)
        animation_data = None

        def keyframe_insert(self, **kwargs):
            pass

    root = Root()
    light = SimpleNamespace(parent=root, get=lambda key: "optic", scale=(1, 1, 1))
    keys = []
    light.keyframe_insert = lambda **kw: keys.append(kw)
    light.data = SimpleNamespace(materials=[SimpleNamespace(node_tree=SimpleNamespace(nodes=[]))])
    monkeypatch.setattr(nine, "HAS_BPY", True)
    monkeypatch.setattr(nine, "bpy", SimpleNamespace(data=SimpleNamespace(objects={"eye": light})))
    nine.bake(root, {"optic": [(0, 0), (1, 1)]}, 0)
    assert not keys


def test_build_uses_declared_r045_variant(monkeypatch):
    """Dimension lookup must prefer the chosen variant over a stray first PNG."""
    from rigs import nine

    text = Path(nine.__file__).read_text(encoding="utf-8")
    assert 'variants["r045"]' in text
