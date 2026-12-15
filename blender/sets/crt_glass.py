"""CRT pict-display glass: an emissive plane on the painted glass of the housing.

The plane stands at ``glass_rect_world()`` (2 cm in front of the housing card, sized at
that depth), so it projects onto the painted glass exactly. Its texture is the committed
still ``assets/sets/reliquary_v1/glass/pict-display.png``. A missing still logs one line
and builds nothing (never fails).

bpy imports are isolated so pytest can import this module without Blender.
"""

from __future__ import annotations

from pathlib import Path

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pragma: no cover - exercised only outside Blender
    HAS_BPY = False
    bpy = None  # type: ignore

STILL = Path("assets") / "sets" / "reliquary_v1" / "glass" / "pict-display.png"
GLASS_STRENGTH = 3.0  # CRT glass is a light source: the still alone gives mean luma 25 (< 40)


def _material(png: Path):
    mat = bpy.data.materials.new("Set_glass_mat")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(str(png), check_existing=True)
    texture.image.colorspace_settings.name = "sRGB"
    texture.interpolation = "Linear"
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = GLASS_STRENGTH
    out = nodes.new("ShaderNodeOutputMaterial")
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


def resolve_glass_png(ctx: dict) -> Path | None:
    """The PNG to put on the glass, or None (logged) when there is none to build.

    An explicit ``glass_ref`` (``ctx["opts"]["glass_ref"]``, else the setup's) is resolved
    against ``repo_root`` when relative and never falls back to ``STILL`` when missing, so a
    broken reference surfaces instead of being masked. Without one the committed still is used.
    """
    repo_root = Path(ctx["repo_root"])
    ref = (ctx.get("opts") or {}).get("glass_ref") or getattr(ctx.get("setup"), "glass_ref", None)
    png = Path(ref) if ref is not None else STILL
    if not png.is_absolute():
        png = repo_root / png
    if not png.is_file():
        print(f"[sets] no glass built: {png} missing")
        return None
    return png


def build(ctx: dict) -> None:
    """Add the emissive glass plane under the set root."""
    if not HAS_BPY:
        return
    from slate_stage.sets.reliquary_math import glass_rect_world, portrait_glass_rect_world

    png = resolve_glass_png(ctx)
    if png is None:
        return
    obj = bpy.data.objects.new(
        "Set_glass",
        _mesh(
            portrait_glass_rect_world()
            if ctx.get("set_ref") == "reliquary_portrait_v1"
            else glass_rect_world()
        ),
    )
    obj.data.materials.append(_material(png))
    obj.parent = ctx["root"]
    obj.visible_shadow = False
    obj["slate_set_layer"] = "glass"
    bpy.context.collection.objects.link(obj)
