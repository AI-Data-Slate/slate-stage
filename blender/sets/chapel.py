"""Chapel pass of the reliquary atmosphere: lift, candle banks, incense burner, plume, ember motes.

Called by ``sets.atmosphere.build`` for ``reliquary_v1`` only (``chapel_math.LIFTED_SETS``); the
mechanicus, portrait and primus sets never reach it, and with hooks off the base plate is left as
painted. Every number comes from ``slate_stage.sets.chapel_math``; this module only places Blender
objects, deterministically (no random calls here, no assets):

* the card lift (layer emission scaled) and the boost of the default host key/rim lights;
* candle banks in front of the foreground: a graded wax prism per candle with amber tops and
  drips, a flame card with the shared ``candle_flicker`` flicker, a faint halo, a warm bank light;
* an incense burner prop (lathe-turned brass with foot and flared lip, glowing coal bed, red glow
  light) and, when the scene wants smoke on a volumetric profile, a short wispy plume card whose
  opacity follows the ``smoke`` fx per frame;
* a few slow ember motes on periodic orbits (scene time, never drifting away);
* a faint green spill light in front of the cogitator glass.

bpy imports are isolated so pytest can import this module without Blender.
"""

from __future__ import annotations

import math

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pragma: no cover - exercised only outside Blender
    HAS_BPY = False
    bpy = None  # type: ignore

BANK_LIGHT_ENERGY_W = 16.0
BANK_LIGHT_FORWARD_M = 0.25
BANK_LIGHT_COLOR = (1.0, 0.62, 0.30)
WAX_EMISSION = 0.22  # the wax is lit by the flame it carries: a faint self-glow, not a lamp
# (position, linear RGB): dark foot, cream body, amber top, hot rim
WAX_RAMP = (
    (0.00, (0.20, 0.13, 0.08)),
    (0.22, (0.55, 0.42, 0.26)),
    (0.60, (0.84, 0.70, 0.48)),
    (0.84, (0.92, 0.66, 0.30)),
    (1.00, (1.00, 0.58, 0.20)),
)
BANK_FLAME_SIZE_M = (0.07, 0.15)
FLAME_STRENGTH = 5.0
HALO_SIZE_M = 0.34
HALO_STRENGTH = 0.35
HALO_COLOR = (1.0, 0.55, 0.20)
BURNER_SIDES = 16
EMBER_BED_STRENGTH = 7.0
EMBER_BED_COLOR = (1.0, 0.32, 0.08)
EMBER_BED_SIZE_M = 0.16
BURNER_LIGHT_ENERGY_W = 7.0
BURNER_BREATH_HZ = 0.35
PLUME_COLOR = (0.80, 0.72, 0.62)
PLUME_STRENGTH = 1.1
PLUME_ALPHA = 0.55
PLUME_EVOLVE_PER_S = 0.15  # 4D noise W rate: the wisps change in place, they never drift away
MOTE_SIZE_M = 0.011
MOTE_STRENGTH = 7.0
GLASS_SPILL_ENERGY_W = 60.0
GLASS_SPILL_COLOR = (0.25, 1.0, 0.45)
GLASS_SPILL_FORWARD_M = 0.45


# --- pure helpers (no bpy; unit tested) ---------------------------------------------------
def _plume_wanted(ctx: dict, atm) -> bool:
    """The plume follows the atmosphere volume: a ``smoke`` fx above 0 on a volumetric profile."""
    wants_smoke = any(f.kind == "smoke" and f.intensity > 0 for f in ctx["scene"].fx)
    return bool(wants_smoke and atm._volumetrics(ctx["profile"]))


def _plume_scales(ctx: dict, am, frames) -> list[tuple[int, float, float]]:
    """``[(frame, t, smoke_scale)]``: plume opacity multiplier from the scene fx at time ``t``."""
    fx = ctx["scene"].fx
    return [(frame, t, am.smoke_scale(fx, t)) for frame, t in frames]


def _boost_host_lights(set_ref: str | None = None, camera: str | None = None) -> None:
    """Lift the DEFAULT host key/rim lights of the chapel hosts (set in ``staging``).

    A light with a non-default energy or volume factor (the host-light CLI flags)
    was set by the user:
    it is left alone entirely, energy and volume factor.
    """
    import staging

    from slate_stage.sets.chapel_math import host_light_boost, nine_grade

    grade = nine_grade(set_ref, camera)
    for actor, (key_gain, rim_gain, volume) in host_light_boost(set_ref).items():
        graded = grade is not None and actor == "nine"
        if graded:
            key_gain, rim_gain = grade.key_gain, grade.rim_gain
        for prefix, default, gain in (
            ("HostKey", staging.KEY_ENERGY, key_gain),
            ("HostRim", staging.RIM_ENERGY, rim_gain),
        ):
            obj = bpy.data.objects.get(f"{prefix}_{actor}")
            if (
                obj is None
                or abs(obj.data.energy - default) > 1e-6
                or obj.data.volume_factor != 1.0
            ):
                continue
            obj.data.energy = default * gain
            obj.data.volume_factor = volume
            if graded and prefix == "HostKey":
                obj.data.color = grade.key_color


def _apply_lift(root, cm, set_ref: str = "reliquary_v1") -> None:
    """Scale the Emission strength of each painted layer card by its lift (set in the hook only)."""
    for obj in root.children:
        lift = cm.layer_lift(set_ref, obj.get("slate_set_layer"))
        if lift == 1.0 or not obj.data.materials:
            continue
        for node in obj.data.materials[0].node_tree.nodes:
            if node.bl_idname == "ShaderNodeEmission":
                node.inputs["Strength"].default_value *= lift


# --- meshes and materials -----------------------------------------------------------------
def _prism(name: str, sides: int = 10, closed_top: bool = True):
    """Unit prism (radius 1, height 1) standing on z = 0, for per-object scaling."""
    verts = [(math.cos(2 * math.pi * i / sides), math.sin(2 * math.pi * i / sides), z)
             for z in (0.0, 1.0) for i in range(sides)]  # fmt: skip
    faces = [(i, (i + 1) % sides, sides + (i + 1) % sides, sides + i) for i in range(sides)]
    if closed_top:
        faces.append(tuple(range(sides, 2 * sides)))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    return mesh


def _lathe(name: str, profile, sides: int):
    """Surface of revolution of ``[(radius, height)]``; a radius of 0 closes into one vertex."""
    verts, rings = [], []
    for radius, height in profile:
        if radius <= 0.0:
            rings.append([len(verts)])
            verts.append((0.0, 0.0, height))
            continue
        rings.append(list(range(len(verts), len(verts) + sides)))
        verts += [
            (radius * math.cos(2 * math.pi * i / sides), radius * math.sin(2 * math.pi * i / sides),
             height)
            for i in range(sides)
        ]  # fmt: skip
    faces = []
    for lo, hi in zip(rings, rings[1:], strict=False):
        for i in range(sides):
            j = (i + 1) % sides
            if len(hi) == 1:
                faces.append((lo[i], lo[j], hi[0]))
            else:
                faces.append((lo[i], lo[j], hi[j], hi[i]))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    return mesh


def _math_node(nodes, links, op, a, b=None, clamp=False):
    node = nodes.new("ShaderNodeMath")
    node.operation = op
    node.use_clamp = clamp
    for slot, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            node.inputs[slot].default_value = float(v)
        else:
            links.new(v, node.inputs[slot])
    return node.outputs["Value"]


def _wax_material():
    """Wax graded along the candle (generated Z): dark foot, cream body, amber top; the top edge
    is broken by streaky noise so melted amber runs down the body in irregular drips."""
    mat = bpy.data.materials.new("Set_chapel_wax")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    coord = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(coord.outputs["Generated"], sep.inputs["Vector"])
    mapping = nodes.new("ShaderNodeMapping")
    links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    mapping.inputs["Scale"].default_value = (7.0, 7.0, 1.4)  # tall streaks along the body
    noise = nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "3D"
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = 2.0
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    z = sep.outputs["Z"]
    # drips act only on the upper half: weight z, push the grade down where the noise is high
    upper = _math_node(nodes, links, "MULTIPLY", z, z, clamp=True)
    drip = _math_node(
        nodes, links, "MULTIPLY",
        _math_node(nodes, links, "SUBTRACT", noise.outputs["Fac"], 0.5), upper,
    )  # fmt: skip
    graded = _math_node(nodes, links, "ADD", z, _math_node(nodes, links, "MULTIPLY", drip, 0.7),
                        clamp=True)  # fmt: skip
    ramp = nodes.new("ShaderNodeValToRGB")
    elements = ramp.color_ramp.elements
    for _ in range(len(WAX_RAMP) - len(elements)):
        elements.new(0.5)
    for element, (pos, rgb) in zip(elements, WAX_RAMP, strict=True):
        element.position = pos
        element.color = (*rgb, 1.0)
    links.new(graded, ramp.inputs["Fac"])
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = WAX_EMISSION
    add = nodes.new("ShaderNodeAddShader")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(ramp.outputs["Color"], diffuse.inputs["Color"])
    links.new(ramp.outputs["Color"], emission.inputs["Color"])
    links.new(diffuse.outputs["BSDF"], add.inputs[0])
    links.new(emission.outputs["Emission"], add.inputs[1])
    links.new(add.outputs["Shader"], out.inputs["Surface"])
    return mat


def _brass_material():
    mat = bpy.data.materials.new("Set_chapel_brass")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (0.52, 0.36, 0.14, 1.0)
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (0.52, 0.36, 0.14, 1.0)
    emission.inputs["Strength"].default_value = 0.3
    add = nodes.new("ShaderNodeAddShader")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(diffuse.outputs["BSDF"], add.inputs[0])
    links.new(emission.outputs["Emission"], add.inputs[1])
    links.new(add.outputs["Shader"], out.inputs["Surface"])
    return mat


def _plume_material(cm):
    """Wispy smoke column: a winding, noise-broken ribbon.

    The ribbon centre follows the same travelling wave as ``chapel_math.plume_centerline``
    (mirrored here in shader nodes, zero offset at the bowl); the width grows with height
    (``plume_half_width_m``), the alpha fades in at the bowl and out at the top, a 4D noise whose
    W input follows scene time breaks it into wisps in place (no drift), and the whole opacity is
    multiplied by the keyed ``smoke`` fx scale.
    """
    mat = bpy.data.materials.new("Set_chapel_plume")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()

    def op(name, a, b=None, clamp=False):
        return _math_node(nodes, links, name, a, b, clamp)

    uv = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(uv.outputs["UV"], sep.inputs["Vector"])
    u, v = sep.outputs["X"], sep.outputs["Y"]
    clock = nodes.new("ShaderNodeValue")
    clock.label = "plume_time_s"
    smoke = nodes.new("ShaderNodeValue")
    smoke.label = "smoke_scale"

    phase = op(
        "MULTIPLY",
        op("SUBTRACT", op("MULTIPLY", v, 1.4), op("MULTIPLY", clock.outputs["Value"],
           cm.PLUME_RISE_MPS / cm.PLUME_HEIGHT_M * 1.4)),
        2 * math.pi,
    )  # fmt: skip
    wave = op(
        "ADD",
        op("SINE", phase),
        op("MULTIPLY", op("SINE", op("ADD", op("MULTIPLY", phase, 2.3), 1.1)), 0.35),
    )
    offset = op("MULTIPLY", wave, op("MULTIPLY", v, cm.PLUME_SWAY_M))
    across = op("SUBTRACT", op("MULTIPLY", op("SUBTRACT", u, 0.5), cm.PLUME_WIDTH_M), offset)
    half_width = op("ADD", op("MULTIPLY", v, 0.09), 0.03)
    column = op(
        "POWER",
        op("SUBTRACT", 1.0, op("DIVIDE", op("ABSOLUTE", across), half_width), clamp=True),
        1.8,
    )
    fade_in = op("DIVIDE", v, 0.04, clamp=True)
    fade_out = op("POWER", op("SUBTRACT", 1.0, v, clamp=True), 0.9)

    mapping = nodes.new("ShaderNodeMapping")
    links.new(uv.outputs["UV"], mapping.inputs["Vector"])
    mapping.inputs["Scale"].default_value = (7.0, 9.0, 1.0)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "4D"
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = 3.0
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    wisps = op("MULTIPLY", op("SUBTRACT", noise.outputs["Fac"], 0.34), 3.2, clamp=True)
    alpha = op(
        "MULTIPLY",
        op("MULTIPLY", op("MULTIPLY", column, fade_in), fade_out),
        op("MULTIPLY", wisps, PLUME_ALPHA * 2.0),
    )
    alpha = op("MULTIPLY", alpha, smoke.outputs["Value"], clamp=True)

    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (*PLUME_COLOR, 1.0)
    emission.inputs["Strength"].default_value = PLUME_STRENGTH
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(alpha, mix.inputs["Fac"])
    links.new(clear.outputs["BSDF"], mix.inputs[1])
    links.new(emission.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    mat.surface_render_method = "BLENDED"
    return mat, clock, smoke, noise


# --- builders -----------------------------------------------------------------------------
def _build_banks(ctx, root, am, rm, cm, receivers, atm) -> None:
    fx = ctx["scene"].fx
    frames = atm._frame_times(ctx)
    wax = _wax_material()
    prism = _prism("Set_chapel_candle")
    prism.materials.append(wax)
    halo_mat, _ = atm._soft_emission_material("Set_chapel_halo", HALO_COLOR, HALO_STRENGTH)
    halo_mesh = atm._quad("Set_chapel_halo", HALO_SIZE_M, HALO_SIZE_M)
    halo_mesh.materials.append(halo_mat)
    mechanicus = ctx.get("set_ref") == cm.MECHANICUS_SET
    flame_strength = cm.MECHANICUS_FLAME_STRENGTH if mechanicus else FLAME_STRENGTH
    for bank in cm.candle_banks():
        # one warm light per bank, in front of its tallest flame
        lx, ly = bank["light_px"]
        x, _, z = rm.frame_to_world(lx, ly, cm.BANK_DEPTH_Y)
        light = bpy.data.lights.new(f"Set_chapel_light_{bank['name']}", "POINT")
        light.color = BANK_LIGHT_COLOR
        light.shadow_soft_size = 0.08
        light.use_shadow = False
        obj = atm._link(bpy.data.objects.new(light.name, light), root)
        obj.location = (x, cm.BANK_DEPTH_Y - BANK_LIGHT_FORWARD_M, z)
        if receivers is not None:
            obj.light_linking.receiver_collection = receivers
        index0 = bank["candles"][0]["index"]
        for frame, t in frames:
            light.energy = BANK_LIGHT_ENERGY_W * am.flicker(index0, t, am.candle_depth(fx, t))
            light.keyframe_insert("energy", frame=frame)
        for c in bank["candles"]:
            s = rm._px_to_m(cm.BANK_DEPTH_Y)
            cx, _, base_z = rm.frame_to_world(c["x_px"], c["base_px"], cm.BANK_DEPTH_Y)
            height = c["height_px"] * s
            body = bpy.data.objects.new(f"Set_chapel_candle_{c['index']}", prism)
            body.location = (cx, cm.BANK_DEPTH_Y, base_z)
            body.scale = (c["radius_px"] * s, c["radius_px"] * s, height)
            body.visible_shadow = False
            atm._link(body, root)
            flame_z = base_z + height + BANK_FLAME_SIZE_M[1] * 0.45
            halo = bpy.data.objects.new(f"Set_chapel_halo_{c['index']}", halo_mesh)
            halo.location = (cx, cm.BANK_DEPTH_Y - 0.005, flame_z)
            halo.visible_shadow = False
            atm._link(halo, root)
            mat, emission = atm._soft_emission_material(
                f"Set_chapel_flame_{c['index']}", atm.FLAME_COLOR, flame_strength
            )
            name = f"Set_chapel_flame_{c['index']}"
            flame = bpy.data.objects.new(name, atm._quad(name, *BANK_FLAME_SIZE_M))
            flame.data.materials.append(mat)
            flame.location = (cx, cm.BANK_DEPTH_Y - 0.01, flame_z)
            flame.visible_shadow = False
            atm._link(flame, root)
            strength = emission.inputs["Strength"]
            for frame, t in frames:
                strength.default_value = flame_strength * am.flicker(
                    c["index"], t, am.candle_depth(fx, t)
                )
                strength.keyframe_insert("default_value", frame=frame)


def _build_burner(ctx, root, am, rm, cm, receivers, atm) -> None:
    frames = atm._frame_times(ctx)
    bx, by, bz = cm.burner_world()
    fx_, fy_, fz = cm.burner_foot_world()
    brass = bpy.data.objects.new(
        "Set_chapel_burner",
        _lathe("Set_chapel_burner", cm.burner_profile(), BURNER_SIDES),
    )
    brass.data.materials.append(_brass_material())
    brass.location = (fx_, fy_, fz)
    brass.visible_shadow = False
    atm._link(brass, root)
    # coal bed: a small warm glow just under the lip that breathes slowly
    mat, emission = atm._soft_emission_material(
        "Set_chapel_embers", EMBER_BED_COLOR, EMBER_BED_STRENGTH
    )
    bed = bpy.data.objects.new(
        "Set_chapel_ember_bed",
        atm._quad("Set_chapel_ember_bed", EMBER_BED_SIZE_M, EMBER_BED_SIZE_M),
    )
    bed.data.materials.append(mat)
    bed.location = (bx, by - 0.04, bz - 0.02)
    bed.visible_shadow = False
    atm._link(bed, root)
    light = bpy.data.lights.new("Set_chapel_burner_glow", "POINT")
    light.color = (1.0, 0.35, 0.10)
    light.shadow_soft_size = 0.05
    light.use_shadow = False
    glow = atm._link(bpy.data.objects.new(light.name, light), root)
    glow.location = (bx, by - 0.25, bz + 0.05)
    if receivers is not None:
        glow.light_linking.receiver_collection = receivers
    for frame, t in frames:
        breath = (
            1.0
            + 0.22 * math.sin(2 * math.pi * BURNER_BREATH_HZ * t)
            + 0.08 * math.sin(2 * math.pi * 1.9 * t + 0.7)
        )
        emission.inputs["Strength"].default_value = EMBER_BED_STRENGTH * breath
        emission.inputs["Strength"].keyframe_insert("default_value", frame=frame)
        light.energy = BURNER_LIGHT_ENERGY_W * breath
        light.keyframe_insert("energy", frame=frame)

    if not _plume_wanted(ctx, atm):
        return  # no smoke fx, or a profile without volumetrics: no plume at all
    # plume ribbon: bottom edge at the bowl, one card, camera-facing (normal -Y)
    plume_mat, clock, smoke, noise = _plume_material(cm)
    height = cm.PLUME_HEIGHT_M
    plume = bpy.data.objects.new(
        "Set_chapel_plume", atm._quad("Set_chapel_plume", cm.PLUME_WIDTH_M, height)
    )
    plume.data.materials.append(plume_mat)
    plume.location = (bx, cm.PLUME_Y, bz + height / 2)
    plume.visible_shadow = False
    atm._link(plume, root)
    for frame, t, scale in _plume_scales(ctx, am, frames):
        clock.outputs[0].default_value = t
        clock.outputs[0].keyframe_insert("default_value", frame=frame)
        smoke.outputs[0].default_value = scale
        smoke.outputs[0].keyframe_insert("default_value", frame=frame)
        noise.inputs["W"].default_value = t * PLUME_EVOLVE_PER_S
        noise.inputs["W"].keyframe_insert("default_value", frame=frame)


def _build_motes(ctx, root, cm, atm) -> None:
    mat, _ = atm._soft_emission_material("Set_chapel_mote", atm.EMBER_COLOR, MOTE_STRENGTH)
    mesh = atm._quad("Set_chapel_mote", MOTE_SIZE_M, MOTE_SIZE_M)
    mesh.materials.append(mat)
    frames = atm._frame_times(ctx)  # scene time incl. start_s
    for i in range(cm.EMBER_MOTE_COUNT):
        obj = bpy.data.objects.new(f"Set_chapel_mote_{i:02d}", mesh)
        obj.visible_shadow = False
        atm._link(obj, root)
        for frame, t in frames:
            x, y, z, s = cm.ember_mote_state(i, t)
            obj.location = (x, y - 0.05, z)
            obj.scale = (s, s, s)
            obj.keyframe_insert("location", frame=frame)
            obj.keyframe_insert("scale", frame=frame)


def _build_glass_spill(ctx, root, rm, receivers, atm) -> None:
    rect = rm.glass_rect_world()
    cx, cz = sum(rect["x"]) / 2, sum(rect["z"]) / 2
    light = bpy.data.lights.new("Set_chapel_glass_spill", "POINT")
    light.color = GLASS_SPILL_COLOR
    light.energy = GLASS_SPILL_ENERGY_W
    light.shadow_soft_size = 0.4
    light.use_shadow = False
    obj = atm._link(bpy.data.objects.new(light.name, light), root)
    obj.location = (cx, rect["y"] - GLASS_SPILL_FORWARD_M, cz)
    if receivers is not None:
        obj.light_linking.receiver_collection = receivers


def _is_steel(obj) -> bool:
    """True for the gunmetal armor parts of the screen (their material is ``Mat_Gunmetal*``)."""
    return any(slot.material and "Gunmetal" in slot.material.name for slot in obj.material_slots)


# Meshes at the CRT opening. The warm rim strips must not light them: lit, they wash the green
# phosphor (glass g/r < 1.2) and paint a bright ring on the glass rect (text_readability ring_ink).
# ``_BezelInnerLip`` is the inner wall + inner front rim of the brass bezel (mechanicus_screen).
RIM_EXCLUDED_NAME_PARTS = (
    "_CRT_Phosphor",
    "_CRT_GlassSpec",
    "_InnerFunnel",
    "_RubberGasket",
    "_BezelInnerLip",
)


def _is_crt_inner(obj) -> bool:
    """True for the CRT glass/phosphor dome, funnel, gasket and inner bezel lip meshes."""
    return any(part in obj.name for part in RIM_EXCLUDED_NAME_PARTS)


def _screen_receivers(root) -> dict | None:
    """``{"brass": collection, "steel": collection}`` of the 3D Mechanicus screen meshes, or None.

    The gunmetal armor is split from the brass bezel and every other part so each group gets its
    own rim colour: warm for the brass, a cool neutral for the steel (one warm light on both made
    the gunmetal read as brown brass). The CRT glass, funnel, gasket and inner bezel lip
    (``RIM_EXCLUDED_NAME_PARTS``) join neither group.
    """
    if not hasattr(bpy.types, "ObjectLightLinking"):
        return None
    screens = [o for o in root.children if o.get("slate_set_layer") == "mechanicus_screen_host"]
    if not screens:
        return None
    groups = {
        "brass": bpy.data.collections.new("Set_brass_rim_receivers"),
        "steel": bpy.data.collections.new("Set_steel_rim_receivers"),
    }
    stack = list(screens)
    while stack:
        obj = stack.pop()
        stack.extend(obj.children)
        if obj.type != "MESH":
            continue
        if _is_crt_inner(obj):
            continue  # in neither rim group: no strip ever lights the glass opening
        group = groups["steel" if _is_steel(obj) else "brass"]
        if obj.name not in group.objects:
            group.objects.link(obj)
    return groups


def _build_brass_rim(ctx, root, am, cm, atm) -> None:
    """Strip lights linked to the 3D screen only: warm bevel specular on brass, cool on steel."""
    receivers = _screen_receivers(root)
    if receivers is None:
        return  # no 3D screen under this root (or no light linking): nothing to reflect on
    fx = ctx["scene"].fx
    frames = atm._frame_times(ctx)
    for group, color, gain in (
        ("brass", cm.BRASS_RIM_COLOR, 1.0),
        ("steel", cm.STEEL_RIM_COLOR, cm.STEEL_RIM_GAIN),
    ):
        for spec in cm.brass_rim_lights():
            light = bpy.data.lights.new(f"Set_{group}_rim_{spec['name']}", "AREA")
            light.shape = "RECTANGLE"
            light.size, light.size_y = spec["size"]
            light.color = color
            light.specular_factor = cm.BRASS_RIM_SPECULAR
            light.diffuse_factor = cm.BRASS_RIM_DIFFUSE
            light.volume_factor = 0.0  # surface glints only: never scatter in the haze over glass
            light.use_shadow = False
            obj = atm._link(bpy.data.objects.new(light.name, light), root)
            obj.location = spec["pos"]
            obj.rotation_euler = tuple(math.radians(a) for a in spec["rotation_deg"])
            obj.light_linking.receiver_collection = receivers[group]
            for frame, t in frames:
                # a barely moving candle flicker: the metal glints with the flames, never strobes
                level = 0.88 + 0.12 * am.flicker(spec["index"], t, am.candle_depth(fx, t))
                light.energy = spec["energy_w"] * gain * level
                light.keyframe_insert("energy", frame=frame)


def _funnel_receivers(root, cm):
    """Collection of the CRT funnel meshes of the 3D screen, or None."""
    if not hasattr(bpy.types, "ObjectLightLinking"):
        return None
    stack = [o for o in root.children if o.get("slate_set_layer") == "mechanicus_screen_host"]
    found = []
    while stack:
        obj = stack.pop()
        stack.extend(obj.children)
        if obj.type == "MESH" and cm.FUNNEL_NAME_PART in obj.name:
            found.append(obj)
    if not found:
        return None
    collection = bpy.data.collections.new("Set_funnel_fill_receivers")
    for obj in found:
        collection.objects.link(obj)
    return collection


def _build_brass_fill(ctx, root, cm, atm) -> None:
    """One broad warm reflection per screen group, so the metal is not a black hole."""
    receivers = _screen_receivers(root)
    if receivers is None:
        return
    fills = [(name, coll, cm.BRASS_FILL_ENERGY_W) for name, coll in receivers.items()]
    funnel = _funnel_receivers(root, cm)
    if funnel is not None:
        fills.append(("funnel", funnel, cm.FUNNEL_FILL_ENERGY_W))
    for group, collection, energy_w in fills:
        light = bpy.data.lights.new(f"Set_{group}_fill", "AREA")
        light.shape = "RECTANGLE"
        light.size, light.size_y = cm.BRASS_FILL_SIZE_M
        light.color = cm.BRASS_RIM_COLOR
        light.energy = energy_w
        light.volume_factor = 0.0
        light.use_shadow = False
        obj = atm._link(bpy.data.objects.new(light.name, light), root)
        obj.location = cm.BRASS_FILL_POS
        obj.rotation_euler = tuple(math.radians(a) for a in cm.BRASS_FILL_ROTATION_DEG)
        obj.light_linking.receiver_collection = collection


def build(ctx: dict, am=None, rm=None) -> None:
    """Lift the cards and hosts; add banks, burner, plume, motes and the glass spill."""
    if not HAS_BPY:
        return None
    from sets import atmosphere as atm
    from sets import nine_grade
    from slate_stage.sets import atmosphere_math as _am
    from slate_stage.sets import chapel_math as cm
    from slate_stage.sets import reliquary_math as _rm

    am, rm = am or _am, rm or _rm
    root = ctx["root"]
    receivers = atm._receiver_collection(root)
    set_ref = ctx.get("set_ref")
    _apply_lift(root, cm, set_ref)
    setup = ctx.get("setup")
    camera = cm.camera_for_optics(setup.camera_lens_mm, setup.camera_shift) if setup else None
    _boost_host_lights(set_ref, camera)
    nine_grade.apply(ctx["root"], cm.nine_grade(set_ref, camera), cm, atm)
    _build_banks(ctx, root, am, rm, cm, receivers, atm)
    _build_burner(ctx, root, am, rm, cm, receivers, atm)
    _build_motes(ctx, root, cm, atm)
    _build_glass_spill(ctx, root, rm, receivers, atm)
    if ctx.get("set_ref") in cm.BRASS_RIM_SETS:
        _build_brass_rim(ctx, root, am, cm, atm)
        _build_brass_fill(ctx, root, cm, atm)
    atm._log(f"chapel: {sum(len(b['candles']) for b in cm.candle_banks())} bank candles, burner")
    return None
