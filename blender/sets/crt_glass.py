"""CRT pict-display glass: emissive plane (reliquary) or convex CRT shell (primus_math).

For ``reliquary_v1`` and ``reliquary_portrait_v1``, places an emissive plane at
``glass_rect_world()`` with ``pict-display.png`` (or ``glass_ref``). For
``primus_math_v1``, builds a 3D convex phosphor screen + smoked specular glass
shell with optional image-sequence playback and trace-synced bounce light.

bpy imports are isolated so pytest can import this module without Blender.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pragma: no cover - exercised only outside Blender
    HAS_BPY = False
    bpy = None  # type: ignore

STILL = Path("assets") / "sets" / "reliquary_v1" / "glass" / "pict-display.png"
PRIMUS_STILL = Path("assets") / "sets" / "primus_math_v1" / "glass" / "standby.png"
GLASS_STRENGTH = 3.0  # CRT glass is a light source: the still alone gives mean luma 25 (< 40)
# The floored (reliquary_v1) glass reads too neon in the wide frame at 3.0 (.297 vs .178 reference).
GLASS_STRENGTH_FLOOR = 2.35
_SEQ_RE = re.compile(r"_\d{4}\.png$", re.IGNORECASE)


def _material(png: Path, floor: bool = False):
    """Emissive glass; ``floor`` lightens the texture against a faint green so no glass texel,
    not even the sliver at the edge of ``cog_gap``, falls to black."""
    mat = bpy.data.materials.new("Set_glass_mat")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(str(png), check_existing=True)
    texture.image.colorspace_settings.name = "sRGB"
    texture.interpolation = "Linear"
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = GLASS_STRENGTH_FLOOR if floor else GLASS_STRENGTH
    out = nodes.new("ShaderNodeOutputMaterial")
    if floor:
        from slate_stage.sets.chapel_math import GLASS_FLOOR_RGB

        lighten = nodes.new("ShaderNodeMix")
        lighten.data_type = "RGBA"
        lighten.blend_type = "LIGHTEN"
        lighten.clamp_result = False
        sockets = {s.identifier: s for s in lighten.inputs}
        sockets["Factor_Float"].default_value = 1.0
        sockets["B_Color"].default_value = (*GLASS_FLOOR_RGB, 1.0)
        links.new(texture.outputs["Color"], sockets["A_Color"])
        results = {s.identifier: s for s in lighten.outputs}
        links.new(results["Result_Color"], emission.inputs["Color"])
    else:
        links.new(texture.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], out.inputs["Surface"])
    return mat


def _mesh(rect: dict):
    (x0, x1), (z0, z1), y = rect["x"], rect["z"], rect["y"]
    mesh = bpy.data.meshes.new("Set_glass_mesh")
    # Same winding as the layer cards: face normal -Y, towards the station.
    mesh.from_pydata([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [], [(0, 1, 2, 3)])
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        mesh.uv_layers.active.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.update()
    return mesh


def _convex_mesh(name: str, px_box, y_edge: float, bulge_m: float, plate=None):
    from slate_stage.sets.primus_math import convex_crt_mesh_data

    kw = {"plate": plate} if plate else {}
    verts, faces, uvs = convex_crt_mesh_data(px_box, y_edge, bulge_m, **kw)
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(verts, [], faces)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            uv_layer.data[li].uv = uvs[vi]
        poly.use_smooth = True
    mesh.update()
    return mesh


def _primus_materials(png: Path, ctx: dict):
    opts = ctx.get("opts") or {}
    frame_count = max(1, int(ctx.get("frame_count", 1)))
    fps = max(1, int(ctx.get("fps", 24)))
    start_s = float(ctx.get("start_s", 0.0))
    is_seq = bool(opts.get("glass_sequence")) or (
        frame_count > 1 and bool(_SEQ_RE.search(png.name))
    )

    p_mat = bpy.data.materials.new("CRT_Phosphor_mat")
    p_mat.use_nodes = True
    nodes, links = p_mat.node_tree.nodes, p_mat.node_tree.links
    nodes.clear()

    img = bpy.data.images.load(str(png), check_existing=not is_seq)
    img.colorspace_settings.name = "sRGB"
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Linear"
    if is_seq:
        # Sequences are 1-indexed (<prefix>_0001.png at t=0s -> 1 + round(start_s * fps)).
        img.source = "SEQUENCE"
        tex.image_user.frame_duration = frame_count
        tex.image_user.frame_start = 1
        tex.image_user.frame_offset = int(round(start_s * fps))
        tex.image_user.use_auto_refresh = True

    uv = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    mul_freq = nodes.new("ShaderNodeMath")
    mul_freq.operation = "MULTIPLY"
    mul_freq.inputs[1].default_value = 920.0
    sine = nodes.new("ShaderNodeMath")
    sine.operation = "SINE"
    map_r = nodes.new("ShaderNodeMapRange")
    map_r.inputs["From Min"].default_value = -1.0
    map_r.inputs["From Max"].default_value = 1.0
    map_r.inputs["To Min"].default_value = 0.87
    map_r.inputs["To Max"].default_value = 1.03

    scan_mix = nodes.new("ShaderNodeMix")
    scan_mix.data_type = "RGBA"
    scan_mix.blend_type = "MULTIPLY"
    scan_mix.inputs["Factor"].default_value = 1.0

    em = nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.45
    out = nodes.new("ShaderNodeOutputMaterial")

    links.new(uv.outputs["UV"], sep.inputs["Vector"])
    links.new(sep.outputs["Y"], mul_freq.inputs[0])
    links.new(mul_freq.outputs["Value"], sine.inputs[0])
    links.new(sine.outputs["Value"], map_r.inputs["Value"])
    links.new(tex.outputs["Color"], scan_mix.inputs["A"])
    links.new(map_r.outputs["Result"], scan_mix.inputs["B"])
    links.new(scan_mix.outputs["Result"], em.inputs["Color"])
    links.new(em.outputs["Emission"], out.inputs["Surface"])

    g_mat = bpy.data.materials.new("CRT_Glass_Specular_mat")
    g_mat.use_nodes = True
    gn, gl = g_mat.node_tree.nodes, g_mat.node_tree.links
    gn.clear()
    bsdf = gn.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.04, 0.09, 0.06, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.14
    bsdf.inputs["IOR"].default_value = 1.50
    bsdf.inputs["Alpha"].default_value = 0.11
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.75
        bsdf.inputs["Coat Roughness"].default_value = 0.09
    gout = gn.new("ShaderNodeOutputMaterial")
    gl.new(bsdf.outputs["BSDF"], gout.inputs["Surface"])
    g_mat.surface_render_method = "BLENDED"
    return p_mat, g_mat


def _build_primus_bounce_light(ctx: dict) -> None:
    crt_ld = bpy.data.lights.new("CRT_Bounce", type="AREA")
    crt_ld.size = 0.85
    crt_ld.energy = 14.0
    crt_ld.color = (0.28, 0.98, 0.44)
    crt_lo = bpy.data.objects.new("CRT_Bounce", crt_ld)
    crt_lo.location = (0.0, -0.09, 0.056)
    crt_lo.rotation_euler = (math.radians(-90.0), 0.0, 0.0)
    crt_lo.parent = ctx["root"]
    bpy.context.collection.objects.link(crt_lo)

    trace_ref = (ctx.get("opts") or {}).get("trace_ref")
    if not trace_ref:
        return
    tp = Path(trace_ref)
    if not tp.is_absolute():
        tp = Path(ctx["repo_root"]) / tp
    if not tp.is_file():
        return
    trace = json.loads(tp.read_text(encoding="utf-8"))
    if not trace:
        return
    n_frames = max(1, int(ctx.get("frame_count", 1)))
    n_steps = len(trace)
    edit = bpy.context.preferences.edit
    previous = edit.keyframe_new_interpolation_type
    edit.keyframe_new_interpolation_type = "LINEAR"
    try:
        for frame in range(1, n_frames + 1, 3):
            step_idx = min(
                n_steps - 1,
                int(round((frame - 1) * (n_steps - 1) / float(max(1, n_frames - 1)))),
            )
            rec = trace[step_idx]
            status = str(rec.get("status", ""))
            phase = str(rec.get("phase", ""))
            if "FAULT" in status:
                crt_ld.color = (1.0, 0.22, 0.14)
                crt_ld.energy = 28.0
            elif phase == "SPIKE":
                crt_ld.color = (1.0, 0.72, 0.28)
                crt_ld.energy = 18.0
            else:
                crt_ld.color = (0.28, 0.98, 0.44)
                crt_ld.energy = 14.0
            crt_ld.keyframe_insert("color", frame=frame)
            crt_ld.keyframe_insert("energy", frame=frame)
    finally:
        edit.keyframe_new_interpolation_type = previous


def resolve_glass_png(ctx: dict) -> Path | None:
    """The PNG to put on the glass, or None (logged) when there is none to build."""
    repo_root = Path(ctx["repo_root"])
    ref = (ctx.get("opts") or {}).get("glass_ref") or getattr(ctx.get("setup"), "glass_ref", None)
    is_primus = str(ctx.get("set_ref", "")).startswith("primus_math_")
    default_still = PRIMUS_STILL if is_primus else STILL
    png = Path(ref) if ref is not None else default_still
    if not png.is_absolute():
        png = repo_root / png
    if not png.is_file():
        print(f"[sets] no glass built: {png} missing")
        return None
    return png


def _build_primus_crt(ctx: dict, png: Path) -> None:
    from slate_stage.sets.primus_math import (
        CRT_BOX,
        CRT_BULGE_GLASS,
        CRT_BULGE_PHOSPHOR,
        CRT_Y_GLASS,
        CRT_Y_PHOSPHOR,
    )

    p_mat, g_mat = _primus_materials(png, ctx)
    box, plate = CRT_BOX, None
    if ctx.get("set_ref") == "primus_math_v2":
        from slate_stage.sets.primus_math import V2_CRT_BOX, V2_PLATE_H, V2_PLATE_W

        box, plate = V2_CRT_BOX, (V2_PLATE_W, V2_PLATE_H)
        # 1.45 clips the white-green digit cores; keep them crisp.
        p_mat.node_tree.nodes["Emission"].inputs["Strength"].default_value = 1.1
    phosphor = bpy.data.objects.new(
        "CRT_Phosphor", _convex_mesh("CRT_Phosphor", box, CRT_Y_PHOSPHOR, CRT_BULGE_PHOSPHOR, plate)
    )
    phosphor.data.materials.append(p_mat)
    phosphor.parent = ctx["root"]
    phosphor.visible_shadow = False
    phosphor["slate_set_layer"] = "glass"
    bpy.context.collection.objects.link(phosphor)

    glass = bpy.data.objects.new(
        "CRT_Glass_Specular",
        _convex_mesh("CRT_Glass_Specular", box, CRT_Y_GLASS, CRT_BULGE_GLASS, plate),
    )
    glass.data.materials.append(g_mat)
    glass.parent = ctx["root"]
    glass.visible_shadow = False
    glass["slate_set_layer"] = "glass_specular"
    bpy.context.collection.objects.link(glass)
    _build_primus_bounce_light(ctx)


def build(ctx: dict) -> None:
    """Add the emissive glass plane (or convex Primus CRT) under the set root."""
    if not HAS_BPY:
        return
    from slate_stage.sets.reliquary_math import glass_rect_world, portrait_glass_rect_world

    png = resolve_glass_png(ctx)
    if png is None:
        return
    if ctx.get("set_ref") in ("primus_math_v1", "primus_math_v2"):
        _build_primus_crt(ctx, png)
        return
    obj = bpy.data.objects.new(
        "Set_glass",
        _mesh(
            portrait_glass_rect_world()
            if ctx.get("set_ref") == "reliquary_portrait_v1"
            else glass_rect_world()
        ),
    )
    obj.data.materials.append(_material(png, floor=ctx.get("set_ref") == "reliquary_v1"))
    obj.parent = ctx["root"]
    obj.visible_shadow = False
    obj["slate_set_layer"] = "glass"
    bpy.context.collection.objects.link(obj)
