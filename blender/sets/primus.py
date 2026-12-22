"""Cogitator Primus 3D math-video stage: 4 depth-layered cards, brass recess, and lights.

Geometry comes from ``slate_stage.sets.primus_math``. bpy imports are isolated so
pytest can import this module without Blender.
"""

from __future__ import annotations

import math
from pathlib import Path

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pragma: no cover - exercised only outside Blender
    HAS_BPY = False
    bpy = None  # type: ignore

SET_REF = "primus_math_v1"
EMIT_STRENGTHS = {
    "wall": 0.82,
    "housing": 0.84,
    "vox": 0.84,
    "candles": 0.75,
}


def _layer_mesh(name: str, width: float, height: float):
    hw, hh = width / 2.0, height / 2.0
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(
        [(-hw, 0.0, -hh), (hw, 0.0, -hh), (hw, 0.0, hh), (-hw, 0.0, hh)], [], [(0, 1, 2, 3)]
    )
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        mesh.uv_layers.active.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.update()
    return mesh


def _layer_material(name: str, png: Path, opaque: bool, emit_strength: float):
    mat = bpy.data.materials.new(f"{name}_mat")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(png), check_existing=True)
    tex.image.colorspace_settings.name = "sRGB"
    tex.image.alpha_mode = "STRAIGHT"
    tex.interpolation = "Linear"
    em = nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = emit_strength
    diff = nodes.new("ShaderNodeBsdfDiffuse")
    add = nodes.new("ShaderNodeAddShader")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(tex.outputs["Color"], em.inputs["Color"])
    links.new(tex.outputs["Color"], diff.inputs["Color"])
    links.new(em.outputs["Emission"], add.inputs[0])
    links.new(diff.outputs["BSDF"], add.inputs[1])
    if opaque:
        links.new(add.outputs["Shader"], out.inputs["Surface"])
    else:
        trans = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
        links.new(trans.outputs["BSDF"], mix.inputs[1])
        links.new(add.outputs["Shader"], mix.inputs[2])
        links.new(mix.outputs["Shader"], out.inputs["Surface"])
        mat.surface_render_method = "BLENDED"
    mat.diffuse_color = (1.0, 1.0, 1.0, 1.0)
    return mat


def _build_inner_brass_recess(root, box=(856.0, 286.0, 1894.0, 1134.0), plate=None) -> None:
    from slate_stage.sets.primus_math import PLATE_H, PLATE_W, px_to_world

    plate = plate or (PLATE_W, PLATE_H)
    p0 = px_to_world(box[0], box[1], 0.0, plate)
    p1 = px_to_world(box[2], box[3], 0.0, plate)
    x0, x1 = p0[0], p1[0]
    z1, z0 = p0[2], p1[2]
    y_front, y_back = 0.002, 0.048

    verts = [
        (x0, y_front, z0), (x1, y_front, z0), (x1, y_front, z1), (x0, y_front, z1),
        (x0 + 0.014, y_back, z0 + 0.014), (x1 - 0.014, y_back, z0 + 0.014),
        (x1 - 0.014, y_back, z1 - 0.014), (x0 + 0.014, y_back, z1 - 0.014),
    ]
    faces = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh = bpy.data.meshes.new("CRT_BrassRecess_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()

    mat = bpy.data.materials.new("AgedBrass_mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.38, 0.27, 0.14, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.88
        bsdf.inputs["Roughness"].default_value = 0.36

    obj = bpy.data.objects.new("CRT_BrassRecess", mesh)
    obj.data.materials.append(mat)
    obj.parent = root
    bpy.context.collection.objects.link(obj)


def _setup_stage_lights(root, frame_count: int, fps: int, candle_gain: float = 1.0) -> None:
    for idx, (loc, rot, energy) in enumerate([
        ((-1.0, -1.6, 1.0), (55.0, 0.0, -28.0), 22.0),
        ((1.1, -1.5, 0.95), (56.0, 0.0, 30.0), 28.0),
    ]):
        ld = bpy.data.lights.new(f"GlassSpec_{idx}", type="AREA")
        ld.energy = energy
        ld.size = 1.4
        ld.color = (0.76, 0.88, 0.84)
        lo = bpy.data.objects.new(f"GlassSpec_{idx}", ld)
        lo.location = loc
        lo.rotation_euler = [math.radians(a) for a in rot]
        lo.parent = root
        bpy.context.collection.objects.link(lo)

    n_frames = max(1, int(frame_count))
    edit = bpy.context.preferences.edit
    previous = edit.keyframe_new_interpolation_type
    edit.keyframe_new_interpolation_type = "LINEAR"
    try:
        for idx, cx in enumerate((-1.15, 1.15)):
            ld = bpy.data.lights.new(f"Candle_{idx}", type="POINT")
            ld.color = (1.0, 0.58, 0.22)
            ld.energy = 18.0 * candle_gain
            lo = bpy.data.objects.new(f"Candle_{idx}", ld)
            lo.location = (cx, -0.58, -0.35)
            lo.parent = root
            bpy.context.collection.objects.link(lo)
            for frame in range(1, n_frames + 1, 4):
                t = (frame - 1) / float(max(1, fps))
                flicker = 5.0 * math.sin(t * (3.1 + idx * 0.7)) + 2.0 * math.cos(t * 7.3)
                ld.energy = (16.0 + flicker) * candle_gain
                ld.keyframe_insert("energy", frame=frame)
    finally:
        edit.keyframe_new_interpolation_type = previous


def _zero_world() -> None:
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is None:
        bg = world.node_tree.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.0


def _build_v2_extras(root, layers_dir: Path) -> None:
    """Recess around the 16:10 glass plus the plate's reflection and bezel-spill passes."""
    from slate_stage.sets.primus_math import V2_CRT_HOLE, V2_PLATE_H, V2_PLATE_W, card_dims_at

    plate = (V2_PLATE_W, V2_PLATE_H)
    # The hole has rounded corners: keep the recess walls just outside it.
    x0, y0, x1, y1 = V2_CRT_HOLE
    _build_inner_brass_recess(root, (x0 - 6, y0 - 6, x1 + 6, y1 + 6), plate)
    # reflection sits just in front of the dome, spill just in front of the bezel
    for name, y_m, strength in (("crt_reflection", 0.008, 0.35), ("bezel_spill", -0.004, 0.5)):
        width, height = card_dims_at(y_m, plate)
        obj = bpy.data.objects.new(f"Set_{name}", _layer_mesh(f"Set_{name}", width, height))
        obj.data.materials.append(
            _layer_material(f"Set_{name}", layers_dir / f"{name}.png", False, strength)
        )
        obj.location = (0.0, y_m, 0.0)
        obj.parent = root
        obj["slate_set_layer"] = name
        obj.visible_shadow = False
        bpy.context.collection.objects.link(obj)


def build(ctx: dict):
    """Build the four Primus depth cards, recessed brass frame, and stage lights."""
    if not HAS_BPY:
        return None
    from slate_stage.sets.primus_math import LAYERS, OPAQUE_LAYERS, card_dims_at

    layers_dir = Path(ctx["art_root"]) / ctx.get("art_ref", SET_REF) / "layers"
    root = bpy.data.objects.new("PrimusMathSet", None)
    bpy.context.collection.objects.link(root)
    from slate_stage.sets.primus_math import PLATE_H, PLATE_W, V2_PLATE_H, V2_PLATE_W

    v2 = ctx.get("set_ref") == "primus_math_v2"
    plate = (V2_PLATE_W, V2_PLATE_H) if v2 else (PLATE_W, PLATE_H)
    for name, y_m in LAYERS.items():
        if v2 and name == "candles":
            continue
        width, height = card_dims_at(y_m, plate)
        opaque = name in OPAQUE_LAYERS
        obj = bpy.data.objects.new(f"Set_{name}", _layer_mesh(f"Set_{name}", width, height))
        obj.data.materials.append(
            _layer_material(f"Set_{name}", layers_dir / f"{name}.png", opaque, EMIT_STRENGTHS[name])
        )
        obj.location = (0.0, y_m, 0.0)
        obj.parent = root
        obj["slate_set_layer"] = name
        if not opaque:
            obj.visible_shadow = False
        bpy.context.collection.objects.link(obj)
    if ctx.get("set_ref") == "primus_math_v2":
        _build_v2_extras(root, layers_dir)
    else:
        _build_inner_brass_recess(root)
    gain = 0.15 if v2 else 1.0  # v2 plate already paints the candle glow
    _setup_stage_lights(root, ctx.get("frame_count", 1), ctx.get("fps", 24), gain)
    _zero_world()
    return root
