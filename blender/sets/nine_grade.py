"""IX's grade on the cameras where he is phone-tiny (``chapel_math.NINE_GRADES``).

Called by the chapel hook. Lighting and material only: the rig, its marks and its animation are
untouched. bpy imports are isolated so pytest can import this module without Blender.
"""

from __future__ import annotations

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pragma: no cover - exercised only outside Blender
    HAS_BPY = False
    bpy = None  # type: ignore

TRIM_PARTS = ("scroll", "paper", "backing", "claw")
# card row (from the top) where candles and lid end; the r045 teeth card is a full-height slice
CROWN_ROW = {"skull": 0.12, "teeth": 0.12, "head": 0.22}
CROWN_SOFT = 0.02
PAINT_FLOOR = 0.02  # darker paint than this is not re-saturated
SHADE_FALLOFF = 2.0  # alpha = clamp(falloff * (1 - r)): a dark core with a wide soft border


def part_of(name: str) -> str:
    """``nine_skull`` -> ``skull``: the rig builders name every card ``<actor>_<part>``."""
    return name.rsplit("_", 1)[-1]


def find_nine_root():
    """Root object of the IX rig in the scene, or None."""
    from slate_stage.sets.chapel_math import NINE_RIG

    return next((o for o in bpy.data.objects if o.get("slate_rig") == NINE_RIG), None)


def _math(tree, op, a, b=None, clamp=False):
    from sets.chapel import _math_node

    return _math_node(tree.nodes, tree.links, op, a, b, clamp)


def _bone_color(tree, color, grade, gain):
    """Contrasted card colour, part painted hue and part flat bone tint; the red optic is lifted."""
    nodes, links = tree.nodes, tree.links
    grey = nodes.new("ShaderNodeRGBToBW")
    links.new(color, grey.inputs["Color"])
    curve = nodes.new("ShaderNodeMapRange")
    curve.interpolation_type = "SMOOTHSTEP"
    for socket, value in zip(("From Min", "From Max"), grade.bone_range, strict=True):
        curve.inputs[socket].default_value = value
    links.new(grey.outputs["Val"], curve.inputs["Value"])
    level = _math(tree, "MULTIPLY", curve.outputs["Result"], gain)
    paint = nodes.new("ShaderNodeVectorMath")  # the painted hue at unit luma
    paint.operation = "SCALE"
    links.new(color, paint.inputs[0])
    norm = _math(tree, "DIVIDE", 1.0, _math(tree, "MAXIMUM", grey.outputs["Val"], PAINT_FLOOR))
    links.new(norm, paint.inputs["Scale"])
    hue = nodes.new("ShaderNodeMix")
    hue.data_type = "RGBA"
    hue.inputs[0].default_value = grade.paint_mix
    hue.inputs[6].default_value = (*grade.bone_tint, 1.0)
    links.new(paint.outputs[0], hue.inputs[7])
    bone = nodes.new("ShaderNodeVectorMath")
    bone.operation = "SCALE"
    links.new(hue.outputs[2], bone.inputs[0])
    links.new(level, bone.inputs["Scale"])
    rgb = nodes.new("ShaderNodeSeparateColor")
    links.new(color, rgb.inputs["Color"])
    pure = _math(tree, "SUBTRACT", rgb.outputs[0], _math(tree, "MULTIPLY", rgb.outputs[1], 2.5))
    red = _math(tree, "MULTIPLY", _math(tree, "SUBTRACT", pure, 0.05), 8.0, clamp=True)
    optic = nodes.new("ShaderNodeVectorMath")
    optic.operation = "SCALE"
    optic.inputs["Scale"].default_value = grade.optic_gain
    links.new(color, optic.inputs[0])
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    links.new(red, mix.inputs[0])
    links.new(bone.outputs[0], mix.inputs[6])
    links.new(optic.outputs[0], mix.inputs[7])
    return mix.outputs[2]


def _crown_gain(tree, row: float, crown: float):
    """``crown`` above ``row`` of the card (candles, lid), 1 on the skull below it."""
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    tree.links.new(uv, split.inputs["Vector"])
    ramp = tree.nodes.new("ShaderNodeMapRange")
    values = (1.0 - row - CROWN_SOFT, 1.0 - row + CROWN_SOFT, 1.0, crown)
    for socket, value in zip(("From Min", "From Max", "To Min", "To Max"), values, strict=True):
        ramp.inputs[socket].default_value = value
    tree.links.new(split.outputs["Y"], ramp.inputs["Value"])
    return ramp.outputs["Result"]


def _grade_card(obj, grade) -> None:
    part = part_of(obj.name)
    for mat in obj.data.materials:
        tree = mat.node_tree
        bsdf = tree.nodes["Principled BSDF"]
        base = bsdf.inputs["Base Color"]
        source = base.links[0].from_socket
        gain = grade.trim_gain if part in TRIM_PARTS else 1.0
        if part in CROWN_ROW:
            gain = _crown_gain(tree, CROWN_ROW[part], grade.crown_gain)
        tree.links.new(_bone_color(tree, source, grade, gain), base)
        bsdf.inputs["Specular IOR Level"].default_value = 0.0  # no milky sheen over the sockets


def _shade_material(opacity: float):
    """Black with a soft elliptical alpha: it only takes light away from what is behind it."""
    mat = bpy.data.materials.new("Set_nine_shade")
    mat.use_nodes = True
    tree = mat.node_tree
    nodes, links = tree.nodes, tree.links
    nodes.clear()
    dist = nodes.new("ShaderNodeVectorMath")
    dist.operation = "DISTANCE"
    dist.inputs[1].default_value = (0.5, 0.5, 0.0)
    links.new(nodes.new("ShaderNodeTexCoord").outputs["UV"], dist.inputs[0])
    away = _math(tree, "SUBTRACT", 1.0, _math(tree, "MULTIPLY", dist.outputs["Value"], 2.0))
    alpha = _math(tree, "MULTIPLY", away, SHADE_FALLOFF, clamp=True)
    black = nodes.new("ShaderNodeEmission")
    black.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    mix = nodes.new("ShaderNodeMixShader")
    links.new(_math(tree, "MULTIPLY", alpha, opacity), mix.inputs["Fac"])
    links.new(nodes.new("ShaderNodeBsdfTransparent").outputs["BSDF"], mix.inputs[1])
    links.new(black.outputs["Emission"], mix.inputs[2])
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    mat.surface_render_method = "BLENDED"
    return mat


def _build_shade(root, nine, grade, cm, atm) -> None:
    card = cm.nine_shade_card(tuple(nine.location), nine.scale[0], grade)
    obj = bpy.data.objects.new("Set_nine_shade", atm._quad("Set_nine_shade", *card["size"]))
    obj.data.materials.append(_shade_material(grade.shade_opacity))
    obj.location = card["center"]
    obj.visible_shadow = False
    atm._link(obj, root)


def apply(root, grade, cm, atm) -> bool:
    """Grade IX and shade the set behind him; False without a grade or without IX in the cast."""
    nine = find_nine_root() if grade is not None else None
    if nine is None:
        return False
    for obj in nine.children_recursive:
        if obj.type == "MESH":
            _grade_card(obj, grade)
    _build_shade(root, nine, grade, cm, atm)
    return True
