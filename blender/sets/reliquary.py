"""Reliquary diorama: four upright layer cards cut from the approved plate.

Geometry comes from ``slate_stage.sets.reliquary_math`` (one station, cards scaled
by their distance so each fills the wide frame). Each card gets Emission (strength
1.0) plus Diffuse BSDF from the same texture, added, with the layer's alpha. The
world background strength is set to 0 so that, without lights, the frame equals
the painting and lights only add.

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

SET_REF = "reliquary_v1"
# (warm multiplier, emission strength) for the painted housing plate on the host-capable chapel:
# a brass lift (R>G>B) so it reads warm brass rather than dark olive (Review #49).
HOUSING_BRASS = ((2.30, 1.80, 0.95), 2.2)
HOUSING_BRASS_GAMMA = 1.6  # > 1 sinks the dark olive body, keeps the painted metal catch-lights


def _layer_mesh(name: str, card: dict):
    half_w, half_h = card["width"] / 2, card["height"] / 2
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    # Upright in the XZ plane, wound so the face normal is -Y (towards the station).
    mesh.from_pydata(
        [
            (-half_w, 0.0, -half_h),
            (half_w, 0.0, -half_h),
            (half_w, 0.0, half_h),
            (-half_w, 0.0, half_h),
        ],
        [],
        [(0, 1, 2, 3)],
    )
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        mesh.uv_layers.active.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.update()
    return mesh


def _layer_material(name: str, png: Path, opaque: bool, brass: tuple | None = None):
    """``brass`` = (warm RGB multiplier, emission strength): lifts the painted housing plate.

    Review #49: the painted housing read dark olive. Only the host-capable chapel passes it; the
    default (None) leaves every other set bit-identical.
    """
    mat = bpy.data.materials.new(f"{name}_mat")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(str(png), check_existing=True)
    texture.image.colorspace_settings.name = "sRGB"
    texture.image.alpha_mode = "STRAIGHT"
    texture.interpolation = "Linear"
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.0
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    add = nodes.new("ShaderNodeAddShader")
    out = nodes.new("ShaderNodeOutputMaterial")
    color = texture.outputs["Color"]
    if brass is not None:
        tint, strength = brass
        # A contrast stretch before the tint: the painted catch-lights of the brass keep (and gain)
        # their level while the dark olive body sinks, so the plate reads as metal with highlights
        # instead of one even brown (Review #49 / PR #62 round 1: housing read 4/10).
        stretch = nodes.new("ShaderNodeGamma")
        stretch.inputs["Gamma"].default_value = HOUSING_BRASS_GAMMA
        links.new(color, stretch.inputs["Color"])
        color = stretch.outputs["Color"]
        warm = nodes.new("ShaderNodeMix")
        warm.data_type = "RGBA"
        warm.blend_type = "MULTIPLY"
        warm.inputs["Factor"].default_value = 1.0
        warm.inputs["B"].default_value = (*tint, 1.0)
        links.new(color, warm.inputs["A"])
        color = warm.outputs["Result"]
        emission.inputs["Strength"].default_value = strength
    links.new(color, emission.inputs["Color"])
    links.new(color, diffuse.inputs["Color"])
    links.new(emission.outputs["Emission"], add.inputs[0])
    links.new(diffuse.outputs["BSDF"], add.inputs[1])
    if opaque:
        links.new(add.outputs["Shader"], out.inputs["Surface"])
    else:
        clear = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        links.new(texture.outputs["Alpha"], mix.inputs["Fac"])
        links.new(clear.outputs["BSDF"], mix.inputs[1])
        links.new(add.outputs["Shader"], mix.inputs[2])
        links.new(mix.outputs["Shader"], out.inputs["Surface"])
        mat.surface_render_method = "BLENDED"  # no dither noise on the mask edges
    mat.diffuse_color = (1.0, 1.0, 1.0, 1.0)
    return mat


def _zero_world() -> None:
    """Lights only add: the world must not light the Diffuse term of the layers."""
    scene = bpy.context.scene
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is None:
        background = world.node_tree.nodes.new("ShaderNodeBackground")
    background.inputs["Strength"].default_value = 0.0


def build(ctx: dict):
    """Build the four layer cards under an empty root; return the root."""
    if not HAS_BPY:
        return None
    from slate_stage.sets.reliquary_math import LAYERS, layer_card

    layers_dir = Path(ctx["art_root"]) / ctx.get("art_ref", SET_REF) / "layers"
    root = bpy.data.objects.new("ReliquarySet", None)
    bpy.context.collection.objects.link(root)
    for name in LAYERS:
        card = layer_card(name)
        obj = bpy.data.objects.new(f"Set_{name}", _layer_mesh(f"Set_{name}", card))
        obj.data.materials.append(
            _layer_material(
                f"Set_{name}",
                layers_dir / f"{name}.png",
                card["opaque"],
                brass=HOUSING_BRASS if name == "housing" and ctx.get("brass_housing") else None,
            )
        )
        obj.location = (0.0, card["y"], card["center_z"])
        obj.parent = root
        obj["slate_set_layer"] = name
        if not card["opaque"]:
            obj.visible_shadow = False  # masked layers cast no shadow
        bpy.context.collection.objects.link(obj)
    _zero_world()
    return root
