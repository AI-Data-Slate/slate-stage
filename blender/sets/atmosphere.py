"""Reliquary atmosphere hook: candle lights and flames, incense volume, embers.

``build(ctx)`` is called by ``sets.registry.build_set`` after the diorama exists (hook
contract in ``docs/SET_FORMAT.md``). Numbers and algorithms live in the pure
``slate_stage.sets.atmosphere_math``; this module only places Blender objects:

* one warm point light per flame cluster, 0.15 m in front of the ``candles`` card, its
  energy keyed on every rendered frame (no drivers);
* a small soft emissive flame card per flame anchor, flickering with its own phase;
* the incense volume (skipped without ``smoke`` fx, or when the profile has no volumetrics),
  a noise that rises by linear keyframes and thins out inside the glass pyramid;
* 44 emissive ember quads on ``ember_tracks``.

Scene ``fx[]`` drives it: ``candle_flicker`` sets the depth inside its span (steady
otherwise), ``smoke`` scales the density. bpy imports are isolated for pytest.
"""

from __future__ import annotations

import json
from pathlib import Path

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pragma: no cover - exercised only outside Blender
    HAS_BPY = False
    bpy = None  # type: ignore

SET_REF = "reliquary_v1"
CANDLE_Y = 0.6  # the ``candles`` card
LIGHT_FORWARD_M = 0.15
LIGHT_COLOR = (1.0, 0.62, 0.30)
LIGHT_RADIUS_M = 0.05
LIGHT_ENERGY_W = 60.0  # tune: aim for a cog_wide luma ratio of 1.06-1.12 against the plate
FLAME_SIZE_M = (0.06, 0.12)
FLAME_COLOR = (1.0, 0.78, 0.42)
FLAME_STRENGTH = 4.0
FLAME_FORWARD_M = 0.01
FLAME_INDEX_BASE = 1000  # flame cards flicker on their own phases, apart from the lights
EMBER_SIZE_M = 0.012
EMBER_COLOR = (1.0, 0.55, 0.20)
EMBER_STRENGTH = 6.0
VOLUME_BOX = ((-3.2, 3.2), (-0.3, 1.5), (-0.6, 3.2))
VOLUME_COLOR = (0.85, 0.78, 0.70)
VOLUME_ANISOTROPY = 0.3
VOLUME_DENSITY = 0.03  # tune (pinned by tests/test_chapel_hook.py)
CHAPEL_VOLUME_DENSITY = 0.04  # reliquary_v1 chapel pass: a thin haze that catches the candle banks
VOLUME_NOISE_SCALE = 1.5
VOLUME_NOISE_DETAIL = 2.0
GLASS_THINNING = 0.78  # density factor 1 - 0.78 * mask inside the glass pyramid


def _log(message: str) -> None:
    print(f"[atmosphere] {message}")


def _quad(name: str, width: float, height: float):
    """An upright quad in the XZ plane, face normal -Y (towards the station)."""
    hw, hh = width / 2, height / 2
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        [(-hw, 0.0, -hh), (hw, 0.0, -hh), (hw, 0.0, hh), (-hw, 0.0, hh)], [], [(0, 1, 2, 3)]
    )
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        mesh.uv_layers.active.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.update()
    return mesh


def _link(obj, root):
    obj.parent = root
    bpy.context.collection.objects.link(obj)
    return obj


def _soft_emission_material(name: str, color, strength: float):
    """Emission with a radial alpha (1 at the centre, 0 at the edge of the UV ellipse)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    uv = nodes.new("ShaderNodeTexCoord")
    dist = nodes.new("ShaderNodeVectorMath")
    dist.operation = "DISTANCE"
    dist.inputs[1].default_value = (0.5, 0.5, 0.0)
    links.new(uv.outputs["UV"], dist.inputs[0])
    scale = nodes.new("ShaderNodeMath")  # 1 - 2 d, clamped
    scale.operation = "MULTIPLY_ADD"
    scale.use_clamp = True
    scale.inputs[1].default_value = -2.0
    scale.inputs[2].default_value = 1.0
    links.new(dist.outputs["Value"], scale.inputs[0])
    falloff = nodes.new("ShaderNodeMath")
    falloff.operation = "POWER"
    falloff.inputs[1].default_value = 1.5
    links.new(scale.outputs["Value"], falloff.inputs[0])
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (*color, 1.0)
    emission.inputs["Strength"].default_value = strength
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(falloff.outputs["Value"], mix.inputs["Fac"])
    links.new(clear.outputs["BSDF"], mix.inputs[1])
    links.new(emission.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    mat.surface_render_method = "BLENDED"
    return mat, emission


def _load_anchors(ctx: dict) -> list[tuple[float, float]]:
    """Flame anchors in wide-frame px: staged ``flames.json``, else found on the plate."""
    base = Path(ctx["art_root"]) / ctx.get("art_ref", SET_REF)
    try:
        data = json.loads((base / "flames.json").read_text(encoding="utf-8"))
        return [(float(x), float(y)) for x, y in data["flames"]]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        from PIL import Image

        from slate_stage.qa.plate_parity import plate_crop
        from slate_stage.sets.atmosphere_math import candles_frame_mask, find_flames
        from slate_stage.sets.reliquary_math import BOXES, FRAME_H, FRAME_W

        mask = None
        candles_png = base / "layers" / "candles.png"
        if candles_png.is_file():
            with Image.open(candles_png) as candles:
                mask = candles_frame_mask(candles.convert("RGBA"))
        with Image.open(base / "plate.png") as plate:
            found = find_flames(
                plate_crop(plate, BOXES["cog_wide"], size=(FRAME_W, FRAME_H)), mask=mask
            )
        _log(f"flames.json missing under {base}; found {len(found)} flames on the plate")
        return [(float(x), float(y)) for x, y in found]
    except Exception as exc:  # noqa: BLE001 - never fail a render over missing art
        _log(f"no flame anchors ({exc}); candles skipped")
        return []


def _portrait_rect() -> dict:
    from slate_stage.sets.reliquary_math import portrait_glass_rect_world

    return portrait_glass_rect_world()


def _frame_times(ctx: dict) -> list[tuple[int, float]]:
    fps = ctx["fps"]
    return [(f, ctx["start_s"] + (f - 1) / fps) for f in range(1, ctx["frame_count"] + 1)]


LIT_LAYERS = ("wall", "housing")


def _receiver_collection(root):
    """Collection of the layer cards the candle lights shine on, or None to light everything.

    The ``candles`` card sits 0.15 m behind the lights and the ``foreground`` card is behind
    them (so it gets no light at all): lighting those two paints a hard seam where one ends
    and the next begins (measured +55 luma on the candles card, +2 on the foreground below it).
    The lights therefore only reach the deeper ``housing`` and ``wall`` cards, which fall off
    smoothly, and the flame cards carry the glow at the flames themselves.
    """
    cards = [o for o in root.children if o.get("slate_set_layer") in LIT_LAYERS]
    if not cards or not hasattr(bpy.types, "ObjectLightLinking"):
        return None
    collection = bpy.data.collections.new("Set_candle_receivers")
    for card in cards:
        collection.objects.link(card)
    return collection


def _build_candles(
    ctx: dict, root, anchors, am, rm, light_w: float | None = None, flame_w: float | None = None
) -> None:
    """``light_w`` / ``flame_w`` override ``LIGHT_ENERGY_W`` / ``FLAME_STRENGTH`` (per set)."""
    light_w = LIGHT_ENERGY_W if light_w is None else light_w
    flame_w = FLAME_STRENGTH if flame_w is None else flame_w
    fx = ctx["scene"].fx
    times = _frame_times(ctx)
    clusters = am.cluster(anchors, int(ctx["opts"].get("lights", 12)))
    heaviest = max((w for *_, w in clusters), default=1)
    receivers = _receiver_collection(root)
    for i, (px, py, weight) in enumerate(clusters):
        x, _, z = rm.wide_to_portrait_world(px, py, CANDLE_Y)
        light = bpy.data.lights.new(f"Set_candle_light_{i:02d}", "POINT")
        light.color = LIGHT_COLOR
        light.shadow_soft_size = LIGHT_RADIUS_M
        light.use_shadow = False  # the masked cards cast none; 12 shadowed lights overflow the pool
        base = light_w * weight / heaviest
        obj = _link(bpy.data.objects.new(light.name, light), root)
        obj.location = (x, CANDLE_Y - LIGHT_FORWARD_M, z)
        if receivers is not None:
            obj.light_linking.receiver_collection = receivers
        for frame, t in times:
            light.energy = base * am.flicker(i, t, am.candle_depth(fx, t))
            light.keyframe_insert("energy", frame=frame)
    for i, (px, py) in enumerate(anchors):
        x, _, z = rm.wide_to_portrait_world(px, py, CANDLE_Y)
        mat, emission = _soft_emission_material(f"Set_flame_{i:02d}", FLAME_COLOR, flame_w)
        obj = bpy.data.objects.new(f"Set_flame_{i:02d}", _quad(f"Set_flame_{i:02d}", *FLAME_SIZE_M))
        obj.data.materials.append(mat)
        obj.location = (x, CANDLE_Y - FLAME_FORWARD_M, z)
        obj.visible_shadow = False
        _link(obj, root)
        strength = emission.inputs["Strength"]
        for frame, t in times:
            strength.default_value = flame_w * am.flicker(
                FLAME_INDEX_BASE + i, t, am.candle_depth(fx, t)
            )
            strength.keyframe_insert("default_value", frame=frame)


def _volume_material(ctx: dict, am, duration_s: float, density: float = VOLUME_DENSITY):
    mat = bpy.data.materials.new("Set_incense")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()

    def math(op, a, b=None):
        node = nodes.new("ShaderNodeMath")
        node.operation = op
        for slot, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                node.inputs[slot].default_value = float(v)
            else:
                links.new(v, node.inputs[slot])
        return node.outputs["Value"]

    pos = nodes.new("ShaderNodeNewGeometry").outputs["Position"]  # world space
    xyz = nodes.new("ShaderNodeSeparateXYZ")
    links.new(pos, xyz.inputs["Vector"])
    depth = math("ADD", xyz.outputs["Y"], 8.0)
    slope_x = math("DIVIDE", xyz.outputs["X"], depth)
    slope_z = math("DIVIDE", math("SUBTRACT", xyz.outputs["Z"], 1.35), depth)
    pyramid = am.glass_pyramid(
        _portrait_rect() if ctx.get("set_ref") == "reliquary_portrait_v1" else None
    )

    def inside(slope, bounds):
        return math("MULTIPLY", math("GREATER_THAN", slope, bounds[0]),
                    math("LESS_THAN", slope, bounds[1]))  # fmt: skip

    mask = math("MULTIPLY", inside(slope_x, pyramid["x"]), inside(slope_z, pyramid["z"]))
    thin = math("SUBTRACT", 1.0, math("MULTIPLY", mask, GLASS_THINNING))

    mapping = nodes.new("ShaderNodeMapping")
    links.new(pos, mapping.inputs["Vector"])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "3D"
    noise.inputs["Scale"].default_value = VOLUME_NOISE_SCALE
    noise.inputs["Detail"].default_value = VOLUME_NOISE_DETAIL
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    lumpy = math("ADD", noise.outputs["Fac"], 0.5)

    smoke = nodes.new("ShaderNodeValue")
    smoke.label = "smoke_intensity"
    scaled = math("MULTIPLY", smoke.outputs["Value"], density)
    density = math("MULTIPLY", math("MULTIPLY", lumpy, thin), scaled)

    scatter = nodes.new("ShaderNodeVolumeScatter")
    scatter.inputs["Color"].default_value = (*VOLUME_COLOR, 1.0)
    scatter.inputs["Anisotropy"].default_value = VOLUME_ANISOTROPY
    links.new(density, scatter.inputs["Density"])
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(scatter.outputs["Volume"], out.inputs["Volume"])

    fx, fps = ctx["scene"].fx, ctx["fps"]
    for frame, t in _frame_times(ctx):
        smoke.outputs[0].default_value = am.smoke_scale(fx, t)
        smoke.outputs[0].keyframe_insert("default_value", frame=frame)
    # The noise rises at smoke_speed_mps(37.5): the sample point moves down, the pattern up.
    location = mapping.inputs["Location"]
    last = ctx["frame_count"]
    speed = am.smoke_speed_mps(am.SMOKE_PX_PER_S)
    for frame in (1, last) if last > 1 else (1,):
        location.default_value[2] = -speed * (frame - 1) / fps
        location.keyframe_insert("default_value", index=2, frame=frame)
    return mat


def _build_volume(ctx: dict, root, am, density: float = VOLUME_DENSITY) -> None:
    (x0, x1), (y0, y1), (z0, z1) = VOLUME_BOX
    mesh = bpy.data.meshes.new("Set_incense_box")
    verts = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Set_incense", mesh)
    obj.data.materials.append(_volume_material(ctx, am, ctx["frame_count"] / ctx["fps"], density))
    obj.visible_shadow = False
    _link(obj, root)


def _build_embers(ctx: dict, root, am) -> None:
    mat, _ = _soft_emission_material("Set_ember", EMBER_COLOR, EMBER_STRENGTH)
    mesh = _quad("Set_ember", EMBER_SIZE_M, EMBER_SIZE_M)
    mesh.materials.append(mat)
    fps = ctx["fps"]
    duration = max(ctx["frame_count"] / fps, am.EMBER_STEP_S)
    for i, track in enumerate(am.ember_tracks(am.EMBER_COUNT, 0, duration)):
        obj = bpy.data.objects.new(f"Set_ember_{i:02d}", mesh)
        obj.visible_shadow = False
        _link(obj, root)
        for t, x, y, z in track:
            obj.location = (x, y, z)
            obj.keyframe_insert("location", frame=1 + t * fps)


def _volumetrics(profile) -> bool:
    if profile is None:
        return False
    import profiles  # blender/profiles.py; blender/ is on sys.path under the director

    return bool(profiles.get(profile)["volumetrics"])


def build(ctx: dict) -> None:
    """Add candle lights + flame cards, the incense volume and the embers under ``ctx['root']``."""
    # primus_math_v1 has its own 2.67 m stage lights; reliquary EMBER_X/Z assume ~6 m.
    if not HAS_BPY or ctx.get("set_ref") in ("primus_math_v1", "primus_math_v2"):
        return
    from slate_stage.sets import atmosphere_math as am
    from slate_stage.sets import reliquary_math as rm

    root = ctx["root"]
    edit = bpy.context.preferences.edit
    previous = edit.keyframe_new_interpolation_type
    edit.keyframe_new_interpolation_type = "LINEAR"
    try:
        anchors = _load_anchors(ctx)
        from slate_stage.sets import chapel_math as cm

        mechanicus = ctx.get("set_ref") == cm.MECHANICUS_SET
        if anchors and mechanicus:
            _build_candles(
                ctx, root, anchors, am, rm,
                cm.MECHANICUS_CANDLE_LIGHT_W, cm.MECHANICUS_FLAME_STRENGTH,
            )  # fmt: skip
        elif anchors:
            _build_candles(ctx, root, anchors, am, rm)
        chapel_set = ctx.get("set_ref") in cm.LIFTED_SETS
        wants_smoke = any(f.kind == "smoke" and f.intensity > 0 for f in ctx["scene"].fx)
        if wants_smoke and _volumetrics(ctx["profile"]):
            if mechanicus:
                _build_volume(ctx, root, am, density=cm.MECHANICUS_VOLUME_DENSITY)
            elif chapel_set:
                _build_volume(ctx, root, am, density=CHAPEL_VOLUME_DENSITY)
            else:
                _build_volume(ctx, root, am)
        if chapel_set:  # the chapel pass brings its own sparse motes: never the old 44 as well
            from sets import chapel

            chapel.build(ctx, am, rm)
        else:
            _build_embers(ctx, root, am)
    finally:
        edit.keyframe_new_interpolation_type = previous
    _log(
        f"{len(anchors)} flames, profile={ctx['profile']}, "
        f"{ctx['frame_count']} frames @ {ctx['fps']} fps"
    )
