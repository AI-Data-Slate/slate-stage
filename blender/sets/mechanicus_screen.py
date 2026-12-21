"""Procedural 3D brass Mechanicus cogitator view screen (Blender 5.x, Cycles or EEVEE).

One reusable builder for every view screen, so all of them share the same grim-goth
retro-future gunmetal and tarnished-brass hardware:

* ``reliquary`` (``mechanicus_screen_v1``): the monumental hero display. Chamfered gunmetal
  armor, stepped riveted brass bezel, recessed bronze funnel, convex dual-layer CRT, flanking
  lancet cooling grilles, glowing vacuum-tube banks with ivory gauges, an optical crest, a
  projecting control console (dial, speaker grille, keypad, toggles, pilot jewels), a bolted
  desk plinth, a purity seal and braided power conduits.
* ``compact`` (``mechanicus_screen_compact_v1``): the secondary/exhibit monitor with the same
  armor, bezel, corner bolts and CRT on an armored desk yoke.

Materials use per-pixel Bevel-normal edge wear (``dot(Bevel.Normal, Geometry.Normal)``), never
vertex Pointiness, which bleeds across flat armor plates. Fill, bounce, tube and candle lights
are invisible to glossy rays so no glare patch washes out the screen.

Geometry numbers live in ``slate_stage.sets.mechanicus_screen_math``. ``bpy`` imports are
isolated so pytest can import this module without Blender.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

try:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    HAS_BPY = True
except ImportError:  # pragma: no cover - exercised only outside Blender
    HAS_BPY = False
    bmesh = bpy = Matrix = Vector = None  # type: ignore

from slate_stage.sets.mechanicus_screen_math import (
    _SEQ_RE,  # noqa: F401  (same pattern as crt_glass.py; used via sequence_settings)
    DEFAULT_DESK_Z,
    DEFAULT_SCREEN_SIZES,
    chamfer_rect_ring,
    convex_crt_grid,
    lancet_points,
    screen_dimensions,
    sequence_settings,
    variant_for_set_ref,
)

SET_LAYER = "mechanicus_screen"
ROOT_NAME = "MechanicusScreenSet"


# ---------------------------------------------------------------------------
# Helpers: collections, meshes, materials
# ---------------------------------------------------------------------------


def link_obj(obj, col=None):
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def set_smooth(mesh, smooth: bool = True) -> None:
    if len(mesh.polygons):
        mesh.polygons.foreach_set("use_smooth", [smooth] * len(mesh.polygons))


def new_mesh_obj(name: str, bm, mat=None, parent=None, col=None, smooth=False):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh, smooth)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    if mat is not None:
        obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    link_obj(obj, col)
    return obj


def _new_mat(name: str):
    """New material with a node tree (Blender 5.x exposes one by default; no deprecated flag)."""
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat


# ---------------------------------------------------------------------------
# Materials: true grim-goth oxidized PBR shaders (Bevel-dot micro-edge wear)
# ---------------------------------------------------------------------------


def _mix_rgba(nodes, links, fac_sock, col_a, col_b, blend="MIX"):
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = blend
    mix.clamp_factor = True
    if fac_sock is not None:
        links.new(fac_sock, mix.inputs[0])
    if isinstance(col_a, tuple):
        mix.inputs[6].default_value = col_a
    else:
        links.new(col_a, mix.inputs[6])
    if isinstance(col_b, tuple):
        mix.inputs[7].default_value = col_b
    else:
        links.new(col_b, mix.inputs[7])
    return mix


def _make_metal_material(
    name: str,
    base_col: tuple,
    crevice_col: tuple,
    edge_col: tuple,
    metallic: float = 0.90,
    rough_lo: float = 0.26,
    rough_hi: float = 0.58,
    bump_strength: float = 0.09,
    noise_scale: float = 16.0,
    bevel_radius: float = 0.007,
    wear_radius: float = 0.014,
    wear_amount: float = 0.65,
    verdigris_col: tuple | None = None,
):
    """Weathered metal with Cycles per-pixel Bevel-normal edge wear (zero flat-face bleed)."""
    mat = _new_mat(name)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nodes.new("ShaderNodeTexCoord")

    # Macro patina & oil staining
    n_macro = nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = noise_scale
    n_macro.inputs["Detail"].default_value = 9.0
    n_macro.inputs["Roughness"].default_value = 0.68
    links.new(tex_coord.outputs["Object"], n_macro.inputs["Vector"])

    # Vertical oil/soot streak variation
    streak_map = nodes.new("ShaderNodeMapping")
    streak_map.inputs["Scale"].default_value = (4.5, 4.5, 0.75)
    links.new(tex_coord.outputs["Object"], streak_map.inputs["Vector"])
    n_streak = nodes.new("ShaderNodeTexNoise")
    n_streak.inputs["Scale"].default_value = noise_scale * 0.45
    n_streak.inputs["Detail"].default_value = 6.0
    n_streak.inputs["Roughness"].default_value = 0.62
    links.new(streak_map.outputs["Vector"], n_streak.inputs["Vector"])

    # Fine forged grain / brushed machining scratches
    fine_map = nodes.new("ShaderNodeMapping")
    fine_map.inputs["Scale"].default_value = (1.0, 1.0, 4.2)
    links.new(tex_coord.outputs["Object"], fine_map.inputs["Vector"])
    n_fine = nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = noise_scale * 5.0
    n_fine.inputs["Detail"].default_value = 10.0
    n_fine.inputs["Roughness"].default_value = 0.74
    links.new(fine_map.outputs["Vector"], n_fine.inputs["Vector"])

    # Ambient Occlusion for dark oil/carbon/verdigris buildup in bolts & crevices
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.16
    ao_ramp = nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.25
    ao_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.86
    ao_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

    # Per-pixel sharp-edge wear via dot(Bevel.Normal, Geometry.Normal)
    geom = nodes.new("ShaderNodeNewGeometry")
    bevel_wear = nodes.new("ShaderNodeBevel")
    bevel_wear.samples = 6
    bevel_wear.inputs["Radius"].default_value = wear_radius

    vdot = nodes.new("ShaderNodeVectorMath")
    vdot.operation = "DOT_PRODUCT"
    links.new(bevel_wear.outputs["Normal"], vdot.inputs[0])
    links.new(geom.outputs["Normal"], vdot.inputs[1])

    # dot == 1.0 on flat faces -> 0.0 wear; dot < 0.992 along sharp edges -> crisp wear mask
    edge_map = nodes.new("ShaderNodeMapRange")
    edge_map.clamp = True
    edge_map.inputs["From Min"].default_value = 0.94
    edge_map.inputs["From Max"].default_value = 0.994
    edge_map.inputs["To Min"].default_value = wear_amount
    edge_map.inputs["To Max"].default_value = 0.0
    links.new(vdot.outputs["Value"], edge_map.inputs["Value"])

    # Break up edge wear with macro noise so edges look authentically hand-worn
    edge_break = nodes.new("ShaderNodeMath")
    edge_break.operation = "MULTIPLY"
    edge_break.use_clamp = True
    links.new(edge_map.outputs["Result"], edge_break.inputs[0])
    links.new(n_macro.outputs["Fac"], edge_break.inputs[1])

    # Color stack: macro patina -> streak darken -> crevice grime/verdigris -> crisp edge sheen
    col_var = _mix_rgba(nodes, links, n_macro.outputs["Fac"], crevice_col, base_col)
    col_streak = _mix_rgba(nodes, links, n_streak.outputs["Fac"], crevice_col, col_var.outputs[2])

    deep_col = crevice_col
    if verdigris_col is not None:
        verd = _mix_rgba(nodes, links, n_macro.outputs["Fac"], crevice_col, verdigris_col)
        deep_col = verd.outputs[2]

    col_ao = _mix_rgba(nodes, links, ao_ramp.outputs["Color"], deep_col, col_streak.outputs[2])
    col_final = _mix_rgba(nodes, links, edge_break.outputs["Value"], col_ao.outputs[2], edge_col)
    links.new(col_final.outputs[2], bsdf.inputs["Base Color"])

    # Roughness: shinier along burnished edges, rougher in tarnished/oiled crevices
    rough_map = nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.24
    rough_map.inputs["From Max"].default_value = 0.78
    rough_map.inputs["To Min"].default_value = rough_lo
    rough_map.inputs["To Max"].default_value = rough_hi
    links.new(n_macro.outputs["Fac"], rough_map.inputs["Value"])

    ao_inv = nodes.new("ShaderNodeMath")
    ao_inv.operation = "SUBTRACT"
    ao_inv.inputs[0].default_value = 1.0
    links.new(ao_ramp.outputs["Color"], ao_inv.inputs[1])

    ao_mul = nodes.new("ShaderNodeMath")
    ao_mul.operation = "MULTIPLY"
    ao_mul.inputs[1].default_value = 0.28
    links.new(ao_inv.outputs["Value"], ao_mul.inputs[0])

    rough_add = nodes.new("ShaderNodeMath")
    rough_add.operation = "ADD"
    rough_add.use_clamp = True
    links.new(rough_map.outputs["Result"], rough_add.inputs[0])
    links.new(ao_mul.outputs["Value"], rough_add.inputs[1])

    # Burnished worn edges slightly smoother
    edge_burnish = nodes.new("ShaderNodeMath")
    edge_burnish.operation = "MULTIPLY"
    edge_burnish.inputs[1].default_value = 0.16
    links.new(edge_break.outputs["Value"], edge_burnish.inputs[0])

    rough_final = nodes.new("ShaderNodeMath")
    rough_final.operation = "SUBTRACT"
    rough_final.use_clamp = True
    links.new(rough_add.outputs["Value"], rough_final.inputs[0])
    links.new(edge_burnish.outputs["Value"], rough_final.inputs[1])
    links.new(rough_final.outputs["Value"], bsdf.inputs["Roughness"])

    # Micro-bump + soft Cycles specular edge bevel
    bevel = nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = bevel_radius

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.0025
    links.new(n_fine.outputs["Fac"], bump.inputs["Height"])
    links.new(bevel.outputs["Normal"], bump.inputs["Normal"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def build_material_library() -> dict:
    mats = {}

    # Hero tarnished antique brass (warm bronze-gold, dark oil, subtle verdigris crevices)
    mats["brass"] = _make_metal_material(
        "Mat_AgedBrass",
        base_col=(0.66, 0.43, 0.13, 1.0),
        crevice_col=(0.045, 0.032, 0.016, 1.0),
        edge_col=(1.0, 0.80, 0.38, 1.0),
        metallic=0.94,
        rough_lo=0.14,
        rough_hi=0.38,
        bump_strength=0.08,
        noise_scale=15.0,
        bevel_radius=0.006,
        wear_radius=0.014,
        wear_amount=0.80,
        verdigris_col=(0.032, 0.056, 0.040, 1.0),
    )

    # Brighter burnished brass for lips that must read crisply in low-key shots (desk footplates)
    mats["brass_lip"] = _make_metal_material(
        "Mat_BrassLip",
        base_col=(0.46, 0.31, 0.12, 1.0),
        crevice_col=(0.06, 0.042, 0.02, 1.0),
        edge_col=(0.82, 0.62, 0.30, 1.0),
        metallic=0.94,
        rough_lo=0.20,
        rough_hi=0.44,
        bump_strength=0.06,
        noise_scale=15.0,
        bevel_radius=0.006,
        wear_radius=0.014,
        wear_amount=0.85,
    )

    # Dark oxidized bronze for recessed CRT funnel, console deck plate, and trim collars
    mats["bronze"] = _make_metal_material(
        "Mat_DarkBronze",
        base_col=(0.145, 0.092, 0.042, 1.0),
        crevice_col=(0.022, 0.018, 0.012, 1.0),
        edge_col=(0.38, 0.26, 0.11, 1.0),
        metallic=0.90,
        rough_lo=0.28,
        rough_hi=0.60,
        bump_strength=0.10,
        noise_scale=20.0,
        bevel_radius=0.005,
        wear_radius=0.012,
        wear_amount=0.70,
        verdigris_col=(0.025, 0.044, 0.034, 1.0),
    )

    # Heavy blackened gunmetal forged armor casing (dark charcoal-iron, cool steel edge chips)
    mats["gunmetal"] = _make_metal_material(
        "Mat_GunmetalArmor",
        base_col=(0.058, 0.064, 0.074, 1.0),
        crevice_col=(0.009, 0.010, 0.012, 1.0),
        edge_col=(0.42, 0.41, 0.40, 1.0),
        metallic=0.88,
        rough_lo=0.26,
        rough_hi=0.54,
        bump_strength=0.13,
        noise_scale=13.0,
        bevel_radius=0.008,
        wear_radius=0.016,
        wear_amount=0.68,
    )

    # Worn machined steel for corner hex bolts, louvers, protective bars, switches
    mats["steel"] = _make_metal_material(
        "Mat_WornSteel",
        base_col=(0.13, 0.13, 0.135, 1.0),
        crevice_col=(0.025, 0.026, 0.028, 1.0),
        edge_col=(0.46, 0.44, 0.42, 1.0),
        metallic=0.92,
        rough_lo=0.24,
        rough_hi=0.50,
        bump_strength=0.07,
        noise_scale=24.0,
        bevel_radius=0.004,
        wear_radius=0.010,
        wear_amount=0.75,
    )

    # Matte vulcanized rubber CRT gasket
    gasket = _new_mat("Mat_RubberGasket")
    bsdf = gasket.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.012, 0.016, 0.014, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.82
    mats["gasket"] = gasket

    # Deep soot-black cavity behind speaker mesh & cooling louvers
    cavity = _new_mat("Mat_DarkCavity")
    bsdf = cavity.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.004, 0.005, 0.006, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.08
    bsdf.inputs["Roughness"].default_value = 0.94
    mats["cavity"] = cavity

    # Aged yellowed ivory gauge / dial faces
    ivory = _new_mat("Mat_AgedIvory")
    bsdf = ivory.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.52, 0.43, 0.27, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.46
    mats["ivory"] = ivory

    # Ebonite / bakelite tactile keycaps
    bakelite = _new_mat("Mat_BakeliteKey")
    bsdf = bakelite.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.032, 0.022, 0.016, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.04
    bsdf.inputs["Roughness"].default_value = 0.22
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.40
    mats["bakelite"] = bakelite

    # Crimson purity wax seal + aged parchment scroll
    wax_seal = _new_mat("Mat_PuritySealWax")
    bsdf = wax_seal.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.34, 0.025, 0.020, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.36
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.25
        bsdf.inputs["Subsurface Scale"].default_value = 0.01
    mats["wax_seal"] = wax_seal

    parchment = _new_mat("Mat_Parchment")
    bsdf = parchment.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.48, 0.38, 0.24, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.78
    mats["parchment"] = parchment

    # Braided copper-bronze power conduit (diamond weave bump)
    cable = _new_mat("Mat_BraidedCable")
    nodes, links = cable.node_tree.nodes, cable.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.74
    bsdf.inputs["Roughness"].default_value = 0.48
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tc = nodes.new("ShaderNodeTexCoord")
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (42.0, 42.0, 42.0)
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(45.0))
    links.new(tc.outputs["Object"], mp.inputs["Vector"])
    w1 = nodes.new("ShaderNodeTexWave")
    w1.wave_type = "BANDS"
    w1.bands_direction = "X"
    w1.inputs["Scale"].default_value = 6.0
    w1.inputs["Distortion"].default_value = 1.0
    links.new(mp.outputs["Vector"], w1.inputs["Vector"])
    w2 = nodes.new("ShaderNodeTexWave")
    w2.wave_type = "BANDS"
    w2.bands_direction = "Y"
    w2.inputs["Scale"].default_value = 6.0
    w2.inputs["Distortion"].default_value = 1.0
    links.new(mp.outputs["Vector"], w2.inputs["Vector"])
    comb = nodes.new("ShaderNodeMath")
    comb.operation = "MULTIPLY"
    links.new(w1.outputs["Fac"], comb.inputs[0])
    links.new(w2.outputs["Fac"], comb.inputs[1])
    c_mix = _mix_rgba(
        nodes,
        links,
        comb.outputs["Value"],
        (0.032, 0.020, 0.012, 1.0),
        (0.24, 0.14, 0.06, 1.0),
    )
    links.new(c_mix.outputs[2], bsdf.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.40
    bump.inputs["Distance"].default_value = 0.004
    links.new(comb.outputs["Value"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats["cable"] = cable

    # Optical lenses & pilot jewels
    for key, col, em_col, strength in [
        ("amber_lens", (0.72, 0.28, 0.03, 1.0), (1.0, 0.42, 0.06, 1.0), 3.8),
        ("ruby_lens", (0.62, 0.03, 0.015, 1.0), (1.0, 0.08, 0.03, 1.0), 5.0),
        ("emerald_lens", (0.05, 0.52, 0.26, 1.0), (0.14, 0.96, 0.46, 1.0), 4.0),
        ("tube_filament", (1.0, 0.30, 0.02, 1.0), (1.0, 0.30, 0.02, 1.0), 13.5),
    ]:
        lm = _new_mat(f"Mat_{key}")
        b = lm.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = col
        b.inputs["Roughness"].default_value = 0.08
        b.inputs["IOR"].default_value = 1.54
        if "Coat Weight" in b.inputs:
            b.inputs["Coat Weight"].default_value = 1.0
            b.inputs["Coat Roughness"].default_value = 0.04
        b.inputs["Emission Color"].default_value = em_col
        b.inputs["Emission Strength"].default_value = strength
        mats[key] = lm

    # Smoked vacuum-tube glass envelope (clearer center + crisp warm glossy rim)
    tglass = _new_mat("Mat_TubeGlass")
    gn, gl = tglass.node_tree.nodes, tglass.node_tree.links
    gn.clear()
    gout = gn.new("ShaderNodeOutputMaterial")
    tr = gn.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (0.98, 0.90, 0.78, 1.0)
    glos = gn.new("ShaderNodeBsdfGlossy")
    glos.inputs["Color"].default_value = (1.0, 0.80, 0.50, 1.0)
    glos.inputs["Roughness"].default_value = 0.05
    lw = gn.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.22
    mix = gn.new("ShaderNodeMixShader")
    gl.new(lw.outputs["Fresnel"], mix.inputs["Fac"])
    gl.new(tr.outputs["BSDF"], mix.inputs[1])
    gl.new(glos.outputs["BSDF"], mix.inputs[2])
    gl.new(mix.outputs["Shader"], gout.inputs["Surface"])
    mats["tube_glass"] = tglass

    # Candle wax + rich amber-gradient flame (no white blowout)
    wax = _new_mat("Mat_CandleWax")
    b = wax.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.58, 0.45, 0.28, 1.0)
    b.inputs["Roughness"].default_value = 0.50
    if "Subsurface Weight" in b.inputs:
        b.inputs["Subsurface Weight"].default_value = 0.60
        b.inputs["Subsurface Scale"].default_value = 0.020
    mats["wax"] = wax

    flame = _new_mat("Mat_CandleFlame")
    nodes, links = flame.node_tree.nodes, flame.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    em = nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 8.5
    tc = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.10
    ramp.color_ramp.elements[0].color = (0.90, 0.12, 0.01, 1.0)
    e_mid = ramp.color_ramp.elements.new(0.50)
    e_mid.color = (1.0, 0.46, 0.05, 1.0)
    ramp.color_ramp.elements[2].position = 0.90
    ramp.color_ramp.elements[2].color = (1.0, 0.80, 0.26, 1.0)
    links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], em.inputs["Color"])
    links.new(em.outputs["Emission"], out.inputs["Surface"])
    mats["flame"] = flame

    # Dark Gothic cathedral wall stone / iron & altar desk
    mats["wall"] = _make_metal_material(
        "Mat_GothicWall",
        base_col=(0.018, 0.021, 0.026, 1.0),
        crevice_col=(0.005, 0.006, 0.008, 1.0),
        edge_col=(0.055, 0.052, 0.050, 1.0),
        metallic=0.28,
        rough_lo=0.72,
        rough_hi=0.94,
        bump_strength=0.18,
        noise_scale=4.5,
        bevel_radius=0.010,
        wear_radius=0.018,
        wear_amount=0.35,
    )

    mats["desk"] = _make_metal_material(
        "Mat_AltarDesk",
        base_col=(0.028, 0.025, 0.024, 1.0),
        crevice_col=(0.008, 0.007, 0.007, 1.0),
        edge_col=(0.11, 0.095, 0.080, 1.0),
        metallic=0.45,
        rough_lo=0.42,
        rough_hi=0.74,
        bump_strength=0.14,
        noise_scale=8.0,
        bevel_radius=0.008,
        wear_radius=0.016,
        wear_amount=0.45,
    )

    return mats


def make_crt_materials(
    name_prefix: str,
    image_path: Path | None,
    emission_strength: float = 1.50,
    scanline_freq: float = 480.0,
    scanline_depth: float = 0.11,
    tint_rgb: tuple[float, float, float] = (0.95, 1.0, 0.96),
    sequence: dict | None = None,
):
    """Dual-layer convex CRT phosphor + anti-glare smoked specular glass shaders."""
    # 1. Phosphor screen
    p_mat = _new_mat(f"{name_prefix}_Phosphor_mat")
    nodes, links = p_mat.node_tree.nodes, p_mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    em = nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = emission_strength

    tc = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(tc.outputs["UV"], sep.inputs["Vector"])

    # Horizontal CRT scanlines
    mul_f = nodes.new("ShaderNodeMath")
    mul_f.operation = "MULTIPLY"
    mul_f.inputs[1].default_value = scanline_freq * math.tau
    links.new(sep.outputs["Y"], mul_f.inputs[0])

    sine = nodes.new("ShaderNodeMath")
    sine.operation = "SINE"
    links.new(mul_f.outputs["Value"], sine.inputs[0])

    scan_range = nodes.new("ShaderNodeMapRange")
    scan_range.inputs["From Min"].default_value = -1.0
    scan_range.inputs["From Max"].default_value = 1.0
    scan_range.inputs["To Min"].default_value = 1.0 - scanline_depth
    scan_range.inputs["To Max"].default_value = 1.0 + scanline_depth * 0.2
    links.new(sine.outputs["Value"], scan_range.inputs["Value"])

    # Gentle CRT corner vignette (preserves full legibility inside safe box)
    dx = nodes.new("ShaderNodeMath")
    dx.operation = "SUBTRACT"
    dx.inputs[1].default_value = 0.5
    links.new(sep.outputs["X"], dx.inputs[0])
    dx2 = nodes.new("ShaderNodeMath")
    dx2.operation = "MULTIPLY"
    links.new(dx.outputs["Value"], dx2.inputs[0])
    links.new(dx.outputs["Value"], dx2.inputs[1])

    dy = nodes.new("ShaderNodeMath")
    dy.operation = "SUBTRACT"
    dy.inputs[1].default_value = 0.5
    links.new(sep.outputs["Y"], dy.inputs[0])
    dy2 = nodes.new("ShaderNodeMath")
    dy2.operation = "MULTIPLY"
    links.new(dy.outputs["Value"], dy2.inputs[0])
    links.new(dy.outputs["Value"], dy2.inputs[1])

    r2 = nodes.new("ShaderNodeMath")
    r2.operation = "ADD"
    links.new(dx2.outputs["Value"], r2.inputs[0])
    links.new(dy2.outputs["Value"], r2.inputs[1])

    vig = nodes.new("ShaderNodeMapRange")
    vig.clamp = True
    vig.inputs["From Min"].default_value = 0.18
    vig.inputs["From Max"].default_value = 0.54
    vig.inputs["To Min"].default_value = 1.0
    vig.inputs["To Max"].default_value = 0.68
    links.new(r2.outputs["Value"], vig.inputs["Value"])

    if image_path is not None and image_path.is_file():
        tex = nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(image_path), check_existing=not sequence)
        img.colorspace_settings.name = "sRGB"
        tex.image = img
        tex.extension = "EXTEND"
        tex.interpolation = "Linear"
        if sequence:  # same playback as crt_glass.py (1-indexed <prefix>_0001.png)
            img.source = "SEQUENCE"
            tex.image_user.frame_duration = sequence["frame_duration"]
            tex.image_user.frame_start = sequence["frame_start"]
            tex.image_user.frame_offset = sequence["frame_offset"]
            tex.image_user.use_auto_refresh = sequence["use_auto_refresh"]
        links.new(tc.outputs["UV"], tex.inputs["Vector"])
        src_col = tex.outputs["Color"]
    else:
        bg_mix = _mix_rgba(
            nodes,
            links,
            vig.outputs["Result"],
            (0.005, 0.020, 0.015, 1.0),
            (0.018, 0.085, 0.060, 1.0),
        )
        src_col = bg_mix.outputs[2]

    tint = _mix_rgba(nodes, links, None, src_col, (*tint_rgb, 1.0), blend="MULTIPLY")
    tint.inputs[0].default_value = 1.0

    scan_col = _mix_rgba(
        nodes, links, None, tint.outputs[2], scan_range.outputs["Result"], blend="MULTIPLY"
    )
    scan_col.inputs[0].default_value = 1.0

    vig_col = _mix_rgba(
        nodes, links, None, scan_col.outputs[2], vig.outputs["Result"], blend="MULTIPLY"
    )
    vig_col.inputs[0].default_value = 1.0

    links.new(vig_col.outputs[2], em.inputs["Color"])
    links.new(em.outputs["Emission"], out.inputs["Surface"])

    # 2. Anti-glare smoked curved CRT glass (edge-only grazing sheen, crystal-clear center!)
    g_mat = _new_mat(f"{name_prefix}_GlassSpec_mat")
    gn, gl = g_mat.node_tree.nodes, g_mat.node_tree.links
    gn.clear()

    g_out = gn.new("ShaderNodeOutputMaterial")
    lp = gn.new("ShaderNodeLightPath")
    trans = gn.new("ShaderNodeBsdfTransparent")
    trans.inputs["Color"].default_value = (0.98, 1.0, 0.99, 1.0)

    glossy = gn.new("ShaderNodeBsdfGlossy")
    glossy.inputs["Color"].default_value = (0.52, 0.74, 0.64, 1.0)

    gtc = gn.new("ShaderNodeTexCoord")
    gn_noise = gn.new("ShaderNodeTexNoise")
    gn_noise.inputs["Scale"].default_value = 7.5
    gn_noise.inputs["Detail"].default_value = 4.0
    gl.new(gtc.outputs["Object"], gn_noise.inputs["Vector"])
    g_rough = gn.new("ShaderNodeMapRange")
    g_rough.inputs["From Min"].default_value = 0.2
    g_rough.inputs["From Max"].default_value = 0.8
    g_rough.inputs["To Min"].default_value = 0.10
    g_rough.inputs["To Max"].default_value = 0.24
    gl.new(gn_noise.outputs["Fac"], g_rough.inputs["Value"])
    gl.new(g_rough.outputs["Result"], glossy.inputs["Roughness"])

    # Steep grazing-only reflection curve: almost 0% straight-on, soft sheen along curved edges
    lw = gn.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.25
    pow_n = gn.new("ShaderNodeMath")
    pow_n.operation = "POWER"
    pow_n.inputs[1].default_value = 3.8
    gl.new(lw.outputs["Facing"], pow_n.inputs[0])

    f_scale = gn.new("ShaderNodeMath")
    f_scale.operation = "MULTIPLY"
    f_scale.inputs[1].default_value = 0.22
    gl.new(pow_n.outputs["Value"], f_scale.inputs[0])

    f_add = gn.new("ShaderNodeMath")
    f_add.operation = "ADD"
    f_add.use_clamp = True
    f_add.inputs[1].default_value = 0.008
    gl.new(f_scale.outputs["Value"], f_add.inputs[0])

    mix_glass = gn.new("ShaderNodeMixShader")
    gl.new(f_add.outputs["Value"], mix_glass.inputs["Fac"])
    gl.new(trans.outputs["BSDF"], mix_glass.inputs[1])
    gl.new(glossy.outputs["BSDF"], mix_glass.inputs[2])

    mix_shadow = gn.new("ShaderNodeMixShader")
    gl.new(lp.outputs["Is Shadow Ray"], mix_shadow.inputs["Fac"])
    gl.new(mix_glass.outputs["Shader"], mix_shadow.inputs[1])
    gl.new(trans.outputs["BSDF"], mix_shadow.inputs[2])
    gl.new(mix_shadow.outputs["Shader"], g_out.inputs["Surface"])

    return p_mat, g_mat


# ---------------------------------------------------------------------------
# Geometric Primitives
# ---------------------------------------------------------------------------


def build_lofted_frame(
    name: str,
    profiles: list[tuple[float, float, float, float, bool]],
    mat,
    parent,
    col,
    corner_segs: int = 5,
    smooth: bool = False,
):
    bm = bmesh.new()
    rings = []
    for hw, hh, ch, y, rnd in profiles:
        coords = chamfer_rect_ring(hw, hh, ch, y, corner_segs=corner_segs, rounded=rnd)
        rings.append([bm.verts.new(p) for p in coords])
    n_rings = len(rings)
    n_pts = len(rings[0])
    for r in range(n_rings):
        r_next = (r + 1) % n_rings
        for i in range(n_pts):
            i_next = (i + 1) % n_pts
            bm.faces.new((rings[r][i], rings[r][i_next], rings[r_next][i_next], rings[r_next][i]))
    return new_mesh_obj(name, bm, mat=mat, parent=parent, col=col, smooth=smooth)


def build_solid_oct_plate(
    name: str,
    hw: float,
    hh: float,
    chamfer: float,
    y_front: float,
    y_back: float,
    mat,
    parent,
    col,
    bevel_w: float = 0.010,
):
    bm = bmesh.new()
    front = [bm.verts.new(p) for p in chamfer_rect_ring(hw, hh, chamfer, y_front, corner_segs=1)]
    back = [bm.verts.new(p) for p in chamfer_rect_ring(hw, hh, chamfer, y_back, corner_segs=1)]
    n = len(front)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((front[i], front[j], back[j], back[i]))
    bm.faces.new(front)
    bm.faces.new(list(reversed(back)))
    if bevel_w > 0:
        bmesh.ops.bevel(
            bm, geom=list(bm.edges), offset=bevel_w, segments=2, affect="EDGES", clamp_overlap=True
        )
    return new_mesh_obj(name, bm, mat=mat, parent=parent, col=col, smooth=False)


def build_box(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat,
    parent,
    col,
    bevel_w: float = 0.005,
    rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel_w > 0:
        bmesh.ops.bevel(
            bm, geom=list(bm.edges), offset=bevel_w, segments=2, affect="EDGES", clamp_overlap=True
        )
    obj = new_mesh_obj(name, bm, mat=mat, parent=parent, col=col, smooth=False)
    obj.location = center
    obj.rotation_euler = rot_euler
    return obj


def build_cylinder(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    depth: float,
    segments: int,
    mat,
    parent,
    col,
    axis: str = "Y",
    bevel_w: float = 0.002,
    smooth: bool = True,
):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    if axis == "Y":
        bmesh.ops.rotate(
            bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "X"), verts=bm.verts
        )
    elif axis == "X":
        bmesh.ops.rotate(
            bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"), verts=bm.verts
        )
    if bevel_w > 0:
        cap_edges = [
            e
            for e in bm.edges
            if len(e.link_faces) == 2
            and abs(e.link_faces[0].normal.dot(e.link_faces[1].normal)) < 0.5
        ]
        if cap_edges:
            bmesh.ops.bevel(
                bm, geom=cap_edges, offset=bevel_w, segments=2, affect="EDGES", clamp_overlap=True
            )
    obj = new_mesh_obj(name, bm, mat=mat, parent=parent, col=col, smooth=smooth)
    obj.location = center
    return obj


def build_convex_crt(
    name: str,
    width: float,
    height: float,
    y_base: float,
    bulge: float,
    mat,
    parent,
    col,
    nx: int = 44,
    nz: int = 34,
):
    verts, faces, uvs = convex_crt_grid(width, height, y_base, bulge, nx=nx, nz=nz)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    bverts = [bm.verts.new(v) for v in verts]
    for face in faces:
        f = bm.faces.new([bverts[i] for i in face])
        for loop, vi in zip(f.loops, face, strict=True):
            loop[uv_layer].uv = uvs[vi]
    obj = new_mesh_obj(name, bm, mat=mat, parent=parent, col=col, smooth=True)
    obj.visible_shadow = False
    return obj


def build_gothic_lancet_grille(
    name: str,
    center: tuple[float, float, float],
    width: float,
    height: float,
    mats: dict,
    parent,
    col,
    louver_count: int = 18,
    arch_ratio: float = 0.24,
):
    root = bpy.data.objects.new(name, None)
    root.location = center
    root.parent = parent
    link_obj(root, col)

    arch_h = height * arch_ratio
    outer_pts = lancet_points(width, height, arch_h, n_arch=10)
    inner_pts = lancet_points(width * 0.72, height * 0.89, arch_h * 0.88, n_arch=10)

    bm = bmesh.new()
    n = len(outer_pts)
    r0 = [bm.verts.new((x, 0.028, z)) for x, z in outer_pts]
    r1 = [bm.verts.new((x, -0.022, z)) for x, z in outer_pts]
    r2 = [bm.verts.new((x * 0.94, -0.027, z * 0.985)) for x, z in outer_pts]
    r3 = [bm.verts.new((x, -0.016, z)) for x, z in inner_pts]
    r4 = [bm.verts.new((x, 0.028, z)) for x, z in inner_pts]
    rings = [r0, r1, r2, r3, r4]
    for ri in range(len(rings)):
        rj = (ri + 1) % len(rings)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((rings[ri][i], rings[ri][j], rings[rj][j], rings[rj][i]))
    new_mesh_obj(f"{name}_Frame", bm, mat=mats["brass"], parent=root, col=col, smooth=False)

    bm_bg = bmesh.new()
    bm_bg.faces.new([bm_bg.verts.new((x, 0.024, z)) for x, z in inner_pts])
    new_mesh_obj(f"{name}_Cavity", bm_bg, mat=mats["cavity"], parent=root, col=col, smooth=False)

    # Central Gothic mullion + small trefoil bar
    build_box(
        f"{name}_Mullion",
        (0.0, -0.012, -height * 0.04),
        (width * 0.09, 0.018, height * 0.76),
        mats["brass"],
        root,
        col,
        bevel_w=0.002,
    )

    z_bot = -height * 0.42
    z_top = height * 0.40
    z_spring = height * 0.5 - arch_h
    iw = width * 0.70
    for idx in range(louver_count):
        f = idx / max(1, louver_count - 1)
        z = z_bot + (z_top - z_bot) * f
        if z > z_spring:
            u = min(0.92, (z - z_spring) / max(1e-4, arch_h * 0.88))
            lw = iw * max(0.18, (1.0 - u) ** 0.78)
        else:
            lw = iw
        build_box(
            f"{name}_Louver_{idx:02d}",
            (0.0, 0.004, z),
            (lw, 0.032, 0.008),
            mats["steel"],
            root,
            col,
            bevel_w=0.001,
            rot_euler=(math.radians(32.0), 0.0, 0.0),
        )

    for rz in (-height * 0.46, height * 0.45):
        build_cylinder(
            f"{name}_Rivet_{rz:.2f}",
            (0.0, -0.025, rz),
            0.011,
            0.010,
            12,
            mats["brass"],
            root,
            col,
            bevel_w=0.002,
        )

    return root


def build_vacuum_tube_rack(
    name: str,
    center: tuple[float, float, float],
    side_sign: float,
    scale: float,
    mats: dict,
    parent,
    col,
):
    """Side-mounted Mechanicus vacuum-tube & analog gauge module (plate_primus homage)."""
    root = bpy.data.objects.new(name, None)
    root.location = center
    root.parent = parent
    link_obj(root, col)

    # Armored gunmetal side pod bolted to chassis flank
    build_box(
        f"{name}_Pod",
        (0.0, 0.08 * scale, 0.0),
        (0.20 * scale, 0.24 * scale, 0.92 * scale),
        mats["gunmetal"],
        root,
        col,
        bevel_w=0.008 * scale,
    )
    # Upper & lower brass mounting shelves
    for idx, sz in enumerate((-0.44, -0.04, 0.36)):
        build_box(
            f"{name}_Shelf_{idx}",
            (0.0, 0.01 * scale, sz * scale),
            (0.22 * scale, 0.16 * scale, 0.028 * scale),
            mats["brass"],
            root,
            col,
            bevel_w=0.003 * scale,
        )

    # 2 tiers x 3 glowing amber vacuum tubes (6 per flank, pushed forward for visibility)
    for tier, z_base in enumerate((-0.42, -0.02)):
        for k in range(3):
            tx = (k - 1) * 0.060 * scale
            ty = -0.036 * scale
            tz = (z_base + 0.10) * scale
            # Stepped brass + ceramic socket collar
            build_cylinder(
                f"{name}_Sock_{tier}_{k}",
                (tx, ty, (z_base + 0.028) * scale),
                0.023 * scale,
                0.036 * scale,
                16,
                mats["brass"],
                root,
                col,
                axis="Z",
                bevel_w=0.002 * scale,
            )
            build_cylinder(
                f"{name}_Anode_{tier}_{k}",
                (tx, ty, tz - 0.015 * scale),
                0.014 * scale,
                0.070 * scale,
                12,
                mats["steel"],
                root,
                col,
                axis="Z",
                bevel_w=0.001 * scale,
            )
            # Bright glowing amber heater filament core + upper glow tip
            build_cylinder(
                f"{name}_Fil_{tier}_{k}",
                (tx, ty - 0.004 * scale, tz + 0.012 * scale),
                0.010 * scale,
                0.125 * scale,
                12,
                mats["tube_filament"],
                root,
                col,
                axis="Z",
                bevel_w=0.002 * scale,
            )
            # Smoked glass envelope with dome cap
            env = build_cylinder(
                f"{name}_Glass_{tier}_{k}",
                (tx, ty, tz + 0.010 * scale),
                0.021 * scale,
                0.150 * scale,
                18,
                mats["tube_glass"],
                root,
                col,
                axis="Z",
                bevel_w=0.008 * scale,
            )
            env.visible_shadow = False

    # Protective vertical brass cage rods across the front of the tubes
    for k in (-1.0, 0.0, 1.0):
        build_cylinder(
            f"{name}_CageBar_{k}",
            (k * 0.082 * scale, -0.072 * scale, -0.04 * scale),
            0.0055 * scale,
            0.80 * scale,
            10,
            mats["brass"],
            root,
            col,
            axis="Z",
            bevel_w=0.001 * scale,
        )

    # Top miniature ivory analog pressure gauge with calibration ticks & brass pivot
    gx, gy, gz = 0.0, -0.042 * scale, 0.46 * scale
    build_cylinder(
        f"{name}_GaugeBody",
        (gx, gy + 0.03 * scale, gz),
        0.070 * scale,
        0.07 * scale,
        24,
        mats["brass"],
        root,
        col,
        axis="Y",
        bevel_w=0.004 * scale,
    )
    build_cylinder(
        f"{name}_GaugeFace",
        (gx, gy - 0.006 * scale, gz),
        0.056 * scale,
        0.008 * scale,
        24,
        mats["ivory"],
        root,
        col,
        axis="Y",
        bevel_w=0.001 * scale,
    )
    for tk in range(9):
        ang = math.radians(-135.0 + tk * 33.75)
        build_box(
            f"{name}_GTick_{tk}",
            (
                gx + 0.045 * scale * math.sin(ang),
                gy - 0.011 * scale,
                gz + 0.045 * scale * math.cos(ang),
            ),
            (0.004 * scale, 0.003 * scale, 0.011 * scale),
            mats["gunmetal"],
            root,
            col,
            bevel_w=0.0005,
            rot_euler=(0.0, ang, 0.0),
        )
    build_cylinder(
        f"{name}_GaugePivot",
        (gx, gy - 0.014 * scale, gz),
        0.009 * scale,
        0.008 * scale,
        12,
        mats["brass"],
        root,
        col,
        axis="Y",
        bevel_w=0.001 * scale,
    )
    build_box(
        f"{name}_GaugeNeedle",
        (gx + 0.012 * scale, gy - 0.013 * scale, gz + 0.010 * scale),
        (0.044 * scale, 0.003 * scale, 0.0045 * scale),
        mats["gunmetal"],
        root,
        col,
        bevel_w=0.0005,
        rot_euler=(0.0, -math.radians(38.0 * side_sign), 0.0),
    )

    # Warm amber point light emitted by the vacuum tube bank (glossy off so it never glares CRT)
    ld = bpy.data.lights.new(f"{name}_Glow", type="POINT")
    ld.color = (1.0, 0.42, 0.08)
    ld.energy = 16.0 * (scale * scale)
    ld.shadow_soft_size = 0.08
    lo = bpy.data.objects.new(f"{name}_Glow", ld)
    lo.location = (side_sign * 0.02 * scale, -0.11 * scale, -0.06 * scale)
    lo.visible_glossy = False
    lo.parent = root
    link_obj(lo, col)

    return root


def build_purity_seal(
    name: str, pos: tuple[float, float, float], scale: float, mats: dict, parent, col
):
    """Crimson wax Mechanicus purity seal with embossed brass cog & draped parchment ribbons."""
    root = bpy.data.objects.new(name, None)
    root.location = pos
    root.parent = parent
    link_obj(root, col)

    # Raised scalloped crimson wax seal + recessed brass cog-wheel stamp
    build_cylinder(
        f"{name}_WaxRim",
        (0, -0.010 * scale, 0),
        0.048 * scale,
        0.018 * scale,
        18,
        mats["wax_seal"],
        root,
        col,
        axis="Y",
        bevel_w=0.005 * scale,
    )
    build_cylinder(
        f"{name}_WaxStamp",
        (0, -0.019 * scale, 0),
        0.032 * scale,
        0.010 * scale,
        18,
        mats["wax_seal"],
        root,
        col,
        axis="Y",
        bevel_w=0.002 * scale,
    )
    build_cylinder(
        f"{name}_CogCore",
        (0, -0.023 * scale, 0),
        0.016 * scale,
        0.006 * scale,
        12,
        mats["bronze"],
        root,
        col,
        axis="Y",
        bevel_w=0.001 * scale,
    )

    # Two hanging slightly waved parchment strips with thin ink script bars
    for idx, (ox, length, tilt) in enumerate([(-0.016, 0.25, -4.5), (0.018, 0.20, 6.5)]):
        bm = bmesh.new()
        w = 0.030 * scale
        segs = 10
        prev_row = None
        for s in range(segs + 1):
            t = s / segs
            z = -0.02 * scale - t * length * scale
            y = (-0.008 - 0.010 * math.sin(t * math.pi * 2.2)) * scale
            x_c = ox * scale + t * math.sin(math.radians(tilt)) * length * scale
            v0 = bm.verts.new((x_c - w / 2, y, z))
            v1 = bm.verts.new((x_c + w / 2, y, z))
            if prev_row is not None:
                bm.faces.new((prev_row[0], prev_row[1], v1, v0))
            prev_row = (v0, v1)
        new_mesh_obj(
            f"{name}_Ribbon_{idx}", bm, mat=mats["parchment"], parent=root, col=col, smooth=True
        )
    return root


def build_gothic_speaker_grille(
    name: str,
    center: tuple[float, float, float],
    width: float,
    height: float,
    mats: dict,
    parent,
    col,
):
    root = bpy.data.objects.new(name, None)
    root.location = center
    root.parent = parent
    link_obj(root, col)

    arch_h = height * 0.36
    outer_pts = lancet_points(width, height, arch_h, n_arch=10)
    inner_pts = lancet_points(width * 0.80, height * 0.82, arch_h * 0.84, n_arch=10)

    bm = bmesh.new()
    n = len(outer_pts)
    r0 = [bm.verts.new((x, 0.030, z)) for x, z in outer_pts]
    r1 = [bm.verts.new((x, -0.024, z)) for x, z in outer_pts]
    r2 = [bm.verts.new((x, -0.016, z)) for x, z in inner_pts]
    r3 = [bm.verts.new((x, 0.030, z)) for x, z in inner_pts]
    rings = [r0, r1, r2, r3]
    for ri in range(len(rings)):
        rj = (ri + 1) % len(rings)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((rings[ri][i], rings[ri][j], rings[rj][j], rings[rj][i]))
    new_mesh_obj(f"{name}_Arch", bm, mat=mats["brass"], parent=root, col=col, smooth=False)

    bm_bg = bmesh.new()
    bm_bg.faces.new([bm_bg.verts.new((x, 0.018, z)) for x, z in inner_pts])
    new_mesh_obj(f"{name}_MeshBack", bm_bg, mat=mats["cavity"], parent=root, col=col, smooth=False)

    for k in range(-2, 3):
        rx = k * (width * 0.145)
        rib_h = height * (0.76 - abs(k) * 0.10)
        rz = -height * 0.40 + rib_h * 0.5
        build_box(
            f"{name}_Rib_{k + 2}",
            (rx, -0.008, rz),
            (0.012, 0.022, rib_h),
            mats["brass"],
            root,
            col,
            bevel_w=0.002,
        )

    for row in range(6):
        rz = -height * 0.34 + row * (height * 0.115)
        bw = width * (0.74 if row < 4 else 0.50 if row == 4 else 0.28)
        build_box(
            f"{name}_Bar_{row}",
            (0.0, 0.006, rz),
            (bw, 0.008, 0.007),
            mats["bronze"],
            root,
            col,
            bevel_w=0.001,
        )
    return root


def build_hex_bolt_assembly(
    name: str, pos: tuple[float, float, float], scale: float, mats: dict, parent, col
):
    root = bpy.data.objects.new(name, None)
    root.location = pos
    root.parent = parent
    link_obj(root, col)

    build_cylinder(
        f"{name}_Pocket",
        (0, 0.006, 0),
        0.048 * scale,
        0.020 * scale,
        20,
        mats["gunmetal"],
        root,
        col,
        bevel_w=0.003 * scale,
    )
    build_cylinder(
        f"{name}_Washer",
        (0, -0.004, 0),
        0.039 * scale,
        0.016 * scale,
        20,
        mats["brass"],
        root,
        col,
        bevel_w=0.003 * scale,
    )
    bolt = build_cylinder(
        f"{name}_Hex",
        (0, -0.016, 0),
        0.027 * scale,
        0.024 * scale,
        6,
        mats["steel"],
        root,
        col,
        bevel_w=0.0035 * scale,
        smooth=False,
    )
    bolt.rotation_euler = (0.0, math.radians(15.0), 0.0)
    return root


def build_cable_gland(
    name: str,
    pos: tuple[float, float, float],
    direction: str,
    scale: float,
    mats: dict,
    parent,
    col,
):
    root = bpy.data.objects.new(name, None)
    root.location = pos
    root.parent = parent
    link_obj(root, col)

    axis = "X" if direction in ("L", "R") else "Z"
    sgn = -1.0 if direction in ("L", "D") else 1.0

    def pt(d):
        return (sgn * d, 0.0, 0.0) if axis == "X" else (0.0, 0.0, sgn * d)

    build_cylinder(
        f"{name}_Flange",
        pt(0.018 * scale),
        0.064 * scale,
        0.036 * scale,
        6,
        mats["brass"],
        root,
        col,
        axis=axis,
        bevel_w=0.004 * scale,
        smooth=False,
    )
    for idx, (dist, rad, thick) in enumerate(
        [(0.052, 0.050, 0.022), (0.082, 0.046, 0.020), (0.108, 0.038, 0.024)]
    ):
        build_cylinder(
            f"{name}_Ring{idx}",
            pt(dist * scale),
            rad * scale,
            thick * scale,
            20,
            mats["brass" if idx % 2 == 0 else "bronze"],
            root,
            col,
            axis=axis,
            bevel_w=0.003 * scale,
        )
    return root


def build_braided_cable(
    name: str, points: list[tuple[float, float, float]], radius: float, mat, parent, col
):
    curve_data = bpy.data.curves.new(f"{name}_curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = radius
    curve_data.bevel_resolution = 6
    curve_data.resolution_u = 18
    spline = curve_data.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for bp, p in zip(spline.bezier_points, points, strict=True):
        bp.co = Vector(p)
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    obj = bpy.data.objects.new(name, curve_data)
    obj.data.materials.append(mat)
    obj.parent = parent
    link_obj(obj, col)
    return obj


def build_upper_optical_crest(
    name: str, pos: tuple[float, float, float], scale: float, mats: dict, parent, col
):
    root = bpy.data.objects.new(name, None)
    root.location = pos
    root.parent = parent
    link_obj(root, col)

    build_solid_oct_plate(
        f"{name}_Bracket",
        0.28 * scale,
        0.072 * scale,
        0.048 * scale,
        -0.028 * scale,
        0.026 * scale,
        mats["bronze"],
        root,
        col,
        bevel_w=0.005 * scale,
    )
    for sx in (-1.0, 1.0):
        for k in range(4):
            build_box(
                f"{name}_Fin_{sx}_{k}",
                (sx * (0.145 + k * 0.032) * scale, -0.024 * scale, 0.0),
                (0.015 * scale, 0.030 * scale, (0.082 - k * 0.008) * scale),
                mats["brass"],
                root,
                col,
                bevel_w=0.002 * scale,
            )

    build_cylinder(
        f"{name}_BarrelOuter",
        (0, -0.026 * scale, 0),
        0.096 * scale,
        0.048 * scale,
        28,
        mats["brass"],
        root,
        col,
        bevel_w=0.005 * scale,
    )
    build_cylinder(
        f"{name}_BarrelMid",
        (0, -0.046 * scale, 0),
        0.074 * scale,
        0.034 * scale,
        28,
        mats["bronze"],
        root,
        col,
        bevel_w=0.004 * scale,
    )
    build_cylinder(
        f"{name}_BarrelLip",
        (0, -0.058 * scale, 0),
        0.060 * scale,
        0.018 * scale,
        28,
        mats["brass"],
        root,
        col,
        bevel_w=0.003 * scale,
    )

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=0.049 * scale)
    bmesh.ops.scale(bm, vec=Vector((1.0, 0.52, 1.0)), verts=bm.verts)
    lens = new_mesh_obj(
        f"{name}_Lens", bm, mat=mats["amber_lens"], parent=root, col=col, smooth=True
    )
    lens.location = (0.0, -0.054 * scale, 0.0)

    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            build_cylinder(
                f"{name}_Riv_{sx}_{sz}",
                (sx * 0.24 * scale, -0.032 * scale, sz * 0.036 * scale),
                0.009 * scale,
                0.010 * scale,
                10,
                mats["steel"],
                root,
                col,
                bevel_w=0.0015 * scale,
            )
    return root


def build_lower_control_console(
    name: str,
    width: float,
    z_top: float,
    mats: dict,
    parent,
    col,
):
    root = bpy.data.objects.new(name, None)
    root.location = (0.0, -0.06, z_top - 0.145)
    root.parent = parent
    link_obj(root, col)

    cw = width * 0.78
    ch = 0.27
    build_solid_oct_plate(
        f"{name}_Deck",
        cw / 2.0,
        ch / 2.0,
        0.045,
        -0.088,
        0.24,
        mats["gunmetal"],
        root,
        col,
        bevel_w=0.010,
    )
    build_solid_oct_plate(
        f"{name}_Faceplate",
        cw / 2.0 - 0.030,
        ch / 2.0 - 0.024,
        0.034,
        -0.102,
        -0.078,
        mats["bronze"],
        root,
        col,
        bevel_w=0.006,
    )
    build_box(
        f"{name}_TopRail",
        (0.0, -0.098, ch / 2.0 - 0.008),
        (cw - 0.07, 0.046, 0.022),
        mats["brass"],
        root,
        col,
        bevel_w=0.004,
    )
    build_box(
        f"{name}_BotRail",
        (0.0, -0.098, -ch / 2.0 + 0.008),
        (cw - 0.07, 0.046, 0.022),
        mats["brass"],
        root,
        col,
        bevel_w=0.004,
    )

    # Heavy structural mounting gussets bolting the lower console solidly up into the main chassis
    for sx in (-1.0, 1.0):
        build_box(
            f"{name}_UpperNeck_{int(sx)}",
            (sx * (cw * 0.34), 0.04, ch / 2.0 + 0.045),
            (0.14, 0.22, 0.09),
            mats["gunmetal"],
            root,
            col,
            bevel_w=0.006,
        )
        build_box(
            f"{name}_UpperBracket_{int(sx)}",
            (sx * (cw * 0.34), -0.078, ch / 2.0 + 0.032),
            (0.065, 0.038, 0.075),
            mats["brass"],
            root,
            col,
            bevel_w=0.003,
        )

    # Riveted plinth legs + bolted footplates grounding the console on the altar desk
    for sx in (-1.0, 1.0):
        lx = sx * (cw * 0.38)
        build_box(
            f"{name}_PlinthLeg_{int(sx)}",
            (lx, 0.06, -ch / 2.0 - 0.095),
            (0.17, 0.34, 0.19),
            mats["gunmetal"],
            root,
            col,
            bevel_w=0.008,
        )
        build_box(
            f"{name}_PlinthTrim_{int(sx)}",
            (lx, -0.092, -ch / 2.0 - 0.088),
            (0.19, 0.036, 0.14),
            mats["brass"],
            root,
            col,
            bevel_w=0.004,
        )
        # Wide bolted anchor footplate flush on altar desk
        build_box(
            f"{name}_FootPlate_{int(sx)}",
            (lx, 0.04, -ch / 2.0 - 0.198),
            (0.28, 0.44, 0.036),
            mats["gunmetal"],
            root,
            col,
            bevel_w=0.006,
        )
        build_box(
            f"{name}_FootTrim_{int(sx)}",
            (lx, -0.168, -ch / 2.0 - 0.196),
            (0.27, 0.042, 0.034),
            mats["brass_lip"],
            root,
            col,
            bevel_w=0.006,
        )
        for bx_o in (-0.09, 0.09):
            build_cylinder(
                f"{name}_FootBolt_{int(sx)}_{bx_o:.2f}",
                (lx + bx_o, -0.14, -ch / 2.0 - 0.167),
                0.016,
                0.026,
                6,
                mats["steel"],
                root,
                col,
                axis="Z",
                bevel_w=0.003,
                smooth=False,
            )

    # LEFT: Knurled Brass Rotary Tuning Dial
    dial_x = -cw * 0.30
    dial_root = bpy.data.objects.new(f"{name}_RotaryDial", None)
    dial_root.location = (dial_x, -0.104, 0.0)
    dial_root.parent = root
    link_obj(dial_root, col)

    build_cylinder(
        f"{name}_DialBezel",
        (0, 0.0, 0),
        0.092,
        0.022,
        32,
        mats["brass"],
        dial_root,
        col,
        bevel_w=0.004,
    )
    build_cylinder(
        f"{name}_DialPlate",
        (0, -0.008, 0),
        0.078,
        0.010,
        32,
        mats["ivory"],
        dial_root,
        col,
        bevel_w=0.001,
    )
    for k in range(12):
        ang = k * (math.tau / 12.0)
        build_box(
            f"{name}_Tick_{k}",
            (0.064 * math.cos(ang), -0.014, 0.064 * math.sin(ang)),
            (0.016, 0.004, 0.004),
            mats["gunmetal"],
            dial_root,
            col,
            bevel_w=0.0005,
            rot_euler=(0.0, -ang, 0.0),
        )
    build_cylinder(
        f"{name}_KnobCore",
        (0, -0.028, 0),
        0.046,
        0.042,
        24,
        mats["brass"],
        dial_root,
        col,
        bevel_w=0.004,
    )
    for k in range(16):
        ang = k * (math.tau / 16.0)
        build_box(
            f"{name}_Knurl_{k}",
            (0.046 * math.cos(ang), -0.028, 0.046 * math.sin(ang)),
            (0.006, 0.036, 0.006),
            mats["bronze"],
            dial_root,
            col,
            bevel_w=0.001,
            rot_euler=(0.0, -ang, 0.0),
        )
    build_box(
        f"{name}_Pointer",
        (0.018, -0.052, 0.018),
        (0.052, 0.008, 0.010),
        mats["steel"],
        dial_root,
        col,
        bevel_w=0.0015,
        rot_euler=(0.0, -math.radians(42.0), 0.0),
    )

    # CENTER: Gothic Cathedral Speaker Grille
    build_gothic_speaker_grille(
        f"{name}_SpeakerGrille",
        (0.0, -0.107, 0.026),
        width=0.30,
        height=0.25,
        mats=mats,
        parent=root,
        col=col,
    )

    # RIGHT: 3x3 Mechanical Keypad + Toggles + Pilot Jewels
    pad_x = cw * 0.25
    build_box(
        f"{name}_KeypadBay",
        (pad_x, -0.102, 0.0),
        (0.21, 0.018, 0.18),
        mats["gunmetal"],
        root,
        col,
        bevel_w=0.003,
    )
    rng = random.Random(42)
    for r in range(3):
        for c in range(3):
            kx = pad_x + (c - 1) * 0.056
            kz = (1 - r) * 0.050
            dj = rng.uniform(-0.003, 0.003)
            build_box(
                f"{name}_KeyTrim_{r}_{c}",
                (kx, -0.110, kz),
                (0.044, 0.012, 0.040),
                mats["brass"],
                root,
                col,
                bevel_w=0.002,
            )
            build_box(
                f"{name}_KeyCap_{r}_{c}",
                (kx, -0.122 + dj, kz),
                (0.034, 0.022, 0.031),
                mats["bakelite" if (r, c) != (2, 2) else "brass"],
                root,
                col,
                bevel_w=0.003,
            )

    sw_x = cw * 0.415
    for idx, sz in enumerate((0.045, -0.045)):
        build_cylinder(
            f"{name}_ToggleBase_{idx}",
            (sw_x, -0.108, sz),
            0.016,
            0.018,
            12,
            mats["brass"],
            root,
            col,
            bevel_w=0.002,
        )
        bat = build_cylinder(
            f"{name}_ToggleBat_{idx}",
            (sw_x, -0.130, sz + (0.008 if idx == 0 else -0.008)),
            0.006,
            0.042,
            10,
            mats["steel"],
            root,
            col,
            bevel_w=0.001,
        )
        bat.rotation_euler = (math.radians(24.0 if idx == 0 else -24.0), 0.0, 0.0)

    for sx, mkey in ((-0.205, "ruby_lens"), (0.205, "emerald_lens")):
        build_cylinder(
            f"{name}_PilotBezel_{sx}",
            (sx, -0.106, 0.072),
            0.017,
            0.016,
            16,
            mats["brass"],
            root,
            col,
            bevel_w=0.002,
        )
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=0.0115)
        j = new_mesh_obj(
            f"{name}_Pilot_{sx}", bm, mat=mats[mkey], parent=root, col=col, smooth=True
        )
        j.location = (sx, -0.115, 0.072)

    return root


# ---------------------------------------------------------------------------
# Main Reusable Builder: build_mechanicus_screen()
# ---------------------------------------------------------------------------


def build_mechanicus_screen(
    name: str,
    mats: dict,
    screen_w: float = 1.60,
    screen_h: float = 1.20,
    variant: str = "reliquary",
    image_path: Path | None = None,
    emission_strength: float = 1.45,
    bounce_color: tuple[float, float, float] = (0.95, 0.70, 0.38),
    bounce_energy: float = 14.0,
    tint_rgb: tuple[float, float, float] = (0.95, 1.0, 0.96),
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    desk_z: float = DEFAULT_DESK_Z,
    col=None,
    sequence: dict | None = None,
):
    root = bpy.data.objects.new(name, None)
    root.location = location
    root.rotation_euler = tuple(math.radians(a) for a in rotation_deg)
    link_obj(root, col)

    dims = screen_dimensions(variant, screen_w, screen_h)
    is_full = variant == "reliquary"
    hw, hh, scale = dims.hw, dims.hh, dims.scale
    hw_out, hh_out, ch_out = dims.hw_out, dims.hh_out, dims.ch_out
    depth_housing = dims.depth_housing

    # 1. Outer Heavy Forged Gunmetal Armored Housing
    armor_profiles = [
        (hw_out, hh_out, ch_out, depth_housing, False),
        (hw_out, hh_out, ch_out, 0.025 * scale, False),
        (hw_out - 0.032 * scale, hh_out - 0.032 * scale, ch_out * 0.92, -0.010 * scale, False),
        (hw + 0.120 * scale, hh + 0.120 * scale, 0.145 * scale, -0.010 * scale, False),
        (hw + 0.120 * scale, hh + 0.120 * scale, 0.145 * scale, 0.060 * scale, False),
        (hw + 0.05 * scale, hh + 0.05 * scale, 0.10 * scale, depth_housing, False),
    ]
    build_lofted_frame(
        f"{name}_ArmorShell", armor_profiles, mats["gunmetal"], root, col, corner_segs=4
    )

    build_solid_oct_plate(
        f"{name}_RearPlate",
        hw_out * 0.94,
        hh_out * 0.94,
        ch_out * 0.92,
        depth_housing - 0.04 * scale,
        depth_housing + 0.10 * scale,
        mats["gunmetal"],
        root,
        col,
        bevel_w=0.014 * scale,
    )

    rail_w = (hw_out - ch_out) * 1.85
    build_box(
        f"{name}_TopArmorRail",
        (0.0, 0.04 * scale, hh_out - 0.025 * scale),
        (rail_w, 0.14 * scale, 0.065 * scale),
        mats["gunmetal"],
        root,
        col,
        bevel_w=0.008 * scale,
    )
    if is_full:
        for sx in (-1.0, 1.0):
            for k in range(5):
                vx = sx * (0.36 + k * 0.044) * scale
                build_box(
                    f"{name}_TopVent_{sx}_{k}",
                    (vx, -0.014 * scale, hh_out - 0.055 * scale),
                    (0.018 * scale, 0.026 * scale, 0.065 * scale),
                    mats["cavity"],
                    root,
                    col,
                    bevel_w=0.0015 * scale,
                )

    # 2. Monumental Stepped Tarnished-Brass Viewport Flange
    bw_outer, bh_outer, ch_brass = dims.bezel_hw, dims.bezel_hh, dims.bezel_chamfer
    bezel_profiles = [
        (bw_outer, bh_outer, ch_brass, 0.018 * scale, False),
        (bw_outer, bh_outer, ch_brass, -0.044 * scale, False),
        (
            bw_outer - 0.024 * scale,
            bh_outer - 0.024 * scale,
            ch_brass * 0.92,
            -0.065 * scale,
            False,
        ),
        (hw + 0.064 * scale, hh + 0.064 * scale, 0.105 * scale, -0.065 * scale, False),
        (hw + 0.046 * scale, hh + 0.046 * scale, 0.095 * scale, -0.044 * scale, False),
        (hw + 0.046 * scale, hh + 0.046 * scale, 0.095 * scale, 0.022 * scale, False),
    ]
    # The inner wall (last profile steps) is its own mesh: it lines the CRT opening, within a few
    # px of the QA glass rect, so the chapel rim strips skip it (``chapel._is_crt_inner``) while
    # the outer bezel keeps the warm sheen.
    build_lofted_frame(
        f"{name}_BrassBezel", bezel_profiles[:4], mats["brass"], root, col, corner_segs=5
    )
    build_lofted_frame(
        f"{name}_BezelInnerLip", bezel_profiles[3:], mats["brass"], root, col, corner_segs=5
    )

    # 3. Inner Oxidized-Bronze Recessed Chamfer Funnel
    funnel_profiles = [
        (hw + 0.048 * scale, hh + 0.048 * scale, 0.096 * scale, -0.042 * scale, False),
        (hw + 0.036 * scale, hh + 0.036 * scale, 0.090 * scale, -0.046 * scale, False),
        (hw + 0.004 * scale, hh + 0.004 * scale, 0.088 * scale, 0.040 * scale, True),
        (hw + 0.036 * scale, hh + 0.036 * scale, 0.090 * scale, 0.052 * scale, False),
    ]
    build_lofted_frame(
        f"{name}_InnerFunnel", funnel_profiles, mats["bronze"], root, col, corner_segs=6
    )

    # 4. Black Rubber Retaining Gasket
    gasket_profiles = [
        (hw + 0.010 * scale, hh + 0.010 * scale, 0.090 * scale, 0.028 * scale, True),
        (hw - 0.006 * scale, hh - 0.006 * scale, 0.084 * scale, 0.024 * scale, True),
        (hw - 0.012 * scale, hh - 0.012 * scale, 0.082 * scale, 0.050 * scale, True),
        (hw + 0.010 * scale, hh + 0.010 * scale, 0.090 * scale, 0.054 * scale, True),
    ]
    build_lofted_frame(
        f"{name}_RubberGasket",
        gasket_profiles,
        mats["gasket"],
        root,
        col,
        corner_segs=8,
        smooth=True,
    )

    # 5. Dual-Layer Convex CRT (Phosphor + Anti-Glare Smoked Specular Glass)
    p_mat, g_mat = make_crt_materials(
        name,
        image_path=image_path,
        emission_strength=emission_strength,
        tint_rgb=tint_rgb,
        sequence=sequence,
    )
    bulge = 0.050 * min(screen_w, screen_h)
    build_convex_crt(
        f"{name}_CRT_Phosphor",
        screen_w + 0.012 * scale,
        screen_h + 0.012 * scale,
        y_base=0.048 * scale,
        bulge=bulge,
        mat=p_mat,
        parent=root,
        col=col,
    )
    build_convex_crt(
        f"{name}_CRT_GlassSpec",
        screen_w + 0.014 * scale,
        screen_h + 0.014 * scale,
        y_base=0.037 * scale,
        bulge=bulge * 1.04,
        mat=g_mat,
        parent=root,
        col=col,
    )

    # Phosphor bounce light (diffuse/bezel glow only; glossy off so no rectangular flare on glass)
    if bounce_energy > 0:
        ld = bpy.data.lights.new(f"{name}_CRTBounce", type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = screen_w * 0.78
        ld.size_y = screen_h * 0.72
        ld.color = bounce_color
        ld.energy = bounce_energy * (scale * scale)
        lo = bpy.data.objects.new(f"{name}_CRTBounce", ld)
        lo.location = (0.0, -0.06 * scale, 0.0)
        lo.rotation_euler = (math.radians(-90.0), 0.0, 0.0)
        lo.visible_glossy = False
        lo.parent = root
        link_obj(lo, col)

    # 6. Four Monumental Recessed Corner Hex Bolts
    bx = hw_out - ch_out * 0.62
    bz = hh_out - ch_out * 0.62
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            build_hex_bolt_assembly(
                f"{name}_CornerBolt_{int(sx)}_{int(sz)}",
                (sx * bx, -0.014 * scale, sz * bz),
                scale=(1.15 if is_full else 0.85) * scale,
                mats=mats,
                parent=root,
                col=col,
            )

    # Perimeter machined rivets along the brass bezel
    riv_z_top = hh + 0.100 * scale
    for k in range(-3, 4):
        if k == 0:
            continue
        rx = k * (screen_w * 0.145)
        for sz in (-1.0, 1.0):
            build_cylinder(
                f"{name}_BezelRivTB_{k}_{int(sz)}",
                (rx, -0.067 * scale, sz * riv_z_top),
                0.011 * scale,
                0.012 * scale,
                12,
                mats["steel"],
                root,
                col,
                bevel_w=0.002 * scale,
            )
    riv_x_side = hw + 0.100 * scale
    for k in range(-2, 3):
        rz = k * (screen_h * 0.18)
        for sx in (-1.0, 1.0):
            build_cylinder(
                f"{name}_BezelRivLR_{k}_{int(sx)}",
                (sx * riv_x_side, -0.067 * scale, rz),
                0.011 * scale,
                0.012 * scale,
                12,
                mats["steel"],
                root,
                col,
                bevel_w=0.002 * scale,
            )

    # Bottom-center riveted maintenance plaque
    build_box(
        f"{name}_PlaqueRecess",
        (0.0, -0.058 * scale, -(hh + 0.098 * scale)),
        (0.28 * scale, 0.018 * scale, 0.044 * scale),
        mats["gunmetal"],
        root,
        col,
        bevel_w=0.003 * scale,
    )
    build_box(
        f"{name}_PlaquePlate",
        (0.0, -0.065 * scale, -(hh + 0.098 * scale)),
        (0.24 * scale, 0.010 * scale, 0.030 * scale),
        mats["brass"],
        root,
        col,
        bevel_w=0.002 * scale,
    )

    # 7. Full-Variant Gothic Features
    if is_full:
        grille_x = hw + 0.255 * scale
        for side, sx in (("L", -1.0), ("R", 1.0)):
            build_gothic_lancet_grille(
                f"{name}_LancetGrille_{side}",
                (sx * grille_x, -0.010 * scale, 0.0),
                width=0.175 * scale,
                height=screen_h * 0.86,
                mats=mats,
                parent=root,
                col=col,
                louver_count=18,
            )
            build_vacuum_tube_rack(
                f"{name}_TubeRack_{side}",
                (sx * (hw_out + 0.105 * scale), 0.04 * scale, -0.02 * scale),
                side_sign=sx,
                scale=scale,
                mats=mats,
                parent=root,
                col=col,
            )

        build_upper_optical_crest(
            f"{name}_UpperCrest",
            (0.0, -0.022 * scale, hh + 0.148 * scale),
            scale=scale,
            mats=mats,
            parent=root,
            col=col,
        )
        build_lower_control_console(
            f"{name}_LowerConsole",
            width=screen_w,
            z_top=-hh_out + 0.03 * scale,
            mats=mats,
            parent=root,
            col=col,
        )
        # Crimson purity seal on the lower-right armor flank, clear of the corner hex bolt
        build_purity_seal(
            f"{name}_PuritySeal",
            (hw + 0.23 * scale, -0.032 * scale, -(hh - 0.10 * scale)),
            scale=scale,
            mats=mats,
            parent=root,
            col=col,
        )
    else:
        # Compact variant: top ruby status jewel + grounded armored yoke pedestal
        build_cylinder(
            f"{name}_CompactLampBezel",
            (0.0, -0.060 * scale, hh + 0.098 * scale),
            0.024 * scale,
            0.018 * scale,
            16,
            mats["brass"],
            root,
            col,
            bevel_w=0.003 * scale,
        )
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=0.016 * scale)
        jl = new_mesh_obj(
            f"{name}_CompactLamp", bm, mat=mats["ruby_lens"], parent=root, col=col, smooth=True
        )
        jl.location = (0.0, -0.070 * scale, hh + 0.098 * scale)

        # Grounded heavy brass-trimmed yoke stand reaching cleanly down to desk_z
        local_desk_z = desk_z - location[2]
        stand_top = -hh_out + 0.02 * scale
        stand_h = max(0.18, stand_top - local_desk_z)
        build_box(
            f"{name}_StandNeck",
            (0.0, 0.10 * scale, local_desk_z + stand_h / 2.0),
            (0.24 * scale, 0.18 * scale, stand_h),
            mats["gunmetal"],
            root,
            col,
            bevel_w=0.006 * scale,
        )
        build_box(
            f"{name}_StandRib",
            (0.0, 0.01 * scale, local_desk_z + stand_h / 2.0),
            (0.08 * scale, 0.04 * scale, stand_h * 0.85),
            mats["brass"],
            root,
            col,
            bevel_w=0.003 * scale,
        )
        build_box(
            f"{name}_StandBasePlate",
            (0.0, 0.08 * scale, local_desk_z + 0.032),
            (hw_out * 1.38, 0.42 * scale, 0.064),
            mats["gunmetal"],
            root,
            col,
            bevel_w=0.008 * scale,
        )
        build_box(
            f"{name}_StandBaseTrim",
            (0.0, -0.11 * scale, local_desk_z + 0.032),
            (hw_out * 1.24, 0.04 * scale, 0.036),
            mats["brass"],
            root,
            col,
            bevel_w=0.003 * scale,
        )

    # 8. Grounded Braided Power Conduits & Compression Glands
    local_desk_z = desk_z - location[2]
    cable_z_levels = [0.22 * hh, -0.26 * hh] if is_full else [-0.14 * hh]
    side_x_anchor = (hw_out + 0.20 * scale) if is_full else hw_out
    for side, sx in (("L", -1.0), ("R", 1.0)):
        for idx, cz in enumerate(cable_z_levels):
            gx = sx * side_x_anchor
            gy = (0.14 + idx * 0.06) * scale
            build_cable_gland(
                f"{name}_Gland_{side}_{idx}",
                (gx, gy, cz),
                direction=side,
                scale=(0.82 if is_full else 0.62) * scale,
                mats=mats,
                parent=root,
                col=col,
            )
            c_rad = (0.025 - idx * 0.003) * (1.0 if is_full else 0.72) * scale
            end_x = gx + sx * ((0.30 + idx * 0.09) if is_full else 0.20) * scale
            end_y = gy + (0.22 + idx * 0.08) * scale
            pts = [
                (gx + sx * 0.08 * scale, gy, cz),
                (
                    gx + sx * ((0.22 + idx * 0.06) if is_full else 0.16) * scale,
                    gy + 0.08 * scale,
                    cz - 0.16 * scale,
                ),
                (end_x, end_y, local_desk_z + 0.20),
                (end_x, end_y, local_desk_z + 0.01),
            ]
            build_braided_cable(f"{name}_Cable_{side}_{idx}", pts, c_rad, mats["cable"], root, col)
            # Heavy bolted brass floor-socket flange where each cable enters the altar desk
            build_cylinder(
                f"{name}_DeckBase_{side}_{idx}",
                (end_x, end_y, local_desk_z + 0.014),
                c_rad * 2.5,
                0.028,
                6,
                mats["gunmetal"],
                root,
                col,
                axis="Z",
                bevel_w=0.004,
                smooth=False,
            )
            build_cylinder(
                f"{name}_DeckCollar_{side}_{idx}",
                (end_x, end_y, local_desk_z + 0.044),
                c_rad * 1.75,
                0.048,
                16,
                mats["brass"],
                root,
                col,
                axis="Z",
                bevel_w=0.003,
            )

    if is_full:
        for idx, (x0, x1, sag) in enumerate([(-0.56, -0.20, 0.24), (0.20, 0.56, 0.25)]):
            gx0, gx1 = x0 * scale, x1 * scale
            z_base = -hh_out - 0.22 * scale
            build_cable_gland(
                f"{name}_UnderGland_{idx}a",
                (gx0, 0.08 * scale, z_base + 0.04 * scale),
                "D",
                0.66 * scale,
                mats,
                root,
                col,
            )
            build_cable_gland(
                f"{name}_UnderGland_{idx}b",
                (gx1, 0.12 * scale, z_base + 0.04 * scale),
                "D",
                0.66 * scale,
                mats,
                root,
                col,
            )
            pts = [
                (gx0, 0.08 * scale, z_base - 0.03 * scale),
                ((gx0 + gx1) * 0.5, 0.02 * scale, max(local_desk_z + 0.06, z_base - sag * scale)),
                (gx1, 0.12 * scale, z_base - 0.03 * scale),
            ]
            build_braided_cable(
                f"{name}_UnderLoop_{idx}", pts, 0.022 * scale, mats["cable"], root, col
            )

    return root


# ---------------------------------------------------------------------------
# Atmospheric Mechanicus Gothic Shrine Environment & Lighting
# ---------------------------------------------------------------------------


def build_candle_cluster(
    name: str, base_pos: tuple[float, float, float], mats: dict, parent, col, seed: int = 1
):
    rng = random.Random(seed)
    root = bpy.data.objects.new(name, None)
    root.location = base_pos
    root.parent = parent
    link_obj(root, col)

    # Brass drip tray saucer grounding the candles on the altar desk
    build_cylinder(
        f"{name}_Tray",
        (0.0, 0.0, 0.008),
        0.125,
        0.016,
        24,
        mats["bronze"],
        root,
        col,
        axis="Z",
        bevel_w=0.003,
    )

    specs = [
        (0.0, 0.0, 0.027, 0.26),
        (-0.068, 0.035, 0.023, 0.19),
        (0.062, 0.028, 0.021, 0.15),
        (-0.018, -0.052, 0.018, 0.11),
    ]
    for idx, (ox, oy, rad, h) in enumerate(specs):
        h_var = h * rng.uniform(0.92, 1.08)
        build_cylinder(
            f"{name}_Wax_{idx}",
            (ox, oy, 0.014 + h_var / 2.0),
            rad,
            h_var,
            18,
            mats["wax"],
            root,
            col,
            axis="Z",
            bevel_w=0.004,
        )
        # Small charred wick
        build_cylinder(
            f"{name}_Wick_{idx}",
            (ox, oy, 0.014 + h_var + 0.007),
            0.0022,
            0.014,
            8,
            mats["cavity"],
            root,
            col,
            axis="Z",
            bevel_w=0.0,
        )
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=10, radius=0.012)
        for v in bm.verts:
            v.co.z *= 2.2
            if v.co.z > 0:
                t = v.co.z / (0.012 * 2.2)
                v.co.x *= 1.0 - 0.72 * t
                v.co.y *= 1.0 - 0.72 * t
        fl = new_mesh_obj(
            f"{name}_Flame_{idx}", bm, mat=mats["flame"], parent=root, col=col, smooth=True
        )
        fl.location = (ox, oy, 0.014 + h_var + 0.032)

    # Warm grazing candlelight (glossy off so it illuminates brass/console without glaring on CRT)
    ld = bpy.data.lights.new(f"{name}_Light", type="POINT")
    ld.color = (1.0, 0.50, 0.15)
    ld.energy = 30.0
    ld.shadow_soft_size = 0.07
    lo = bpy.data.objects.new(f"{name}_Light", ld)
    lo.location = (0.0, -0.05, 0.34)
    lo.visible_glossy = False
    lo.parent = root
    link_obj(lo, col)
    return root


def _make_world() -> None:
    """Very dark cathedral world so practical lights and CRT phosphor dominate."""
    world = bpy.data.worlds.new("MechanicusWorld")
    bpy.context.scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()
    w_out = wn.new("ShaderNodeOutputWorld")
    bg = wn.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.008, 0.011, 0.015, 1.0)
    bg.inputs["Strength"].default_value = 0.08
    wl.new(bg.outputs["Background"], w_out.inputs["Surface"])


def build_shrine_environment(mats: dict, desk_z: float = DEFAULT_DESK_Z, col=None, parent=None):
    """Gothic wall, altar desk, candles, chiaroscuro lights and a dark world.

    Returns ``(env_root, candles_left, candles_right)``.
    """
    env_root = bpy.data.objects.new("ShrineEnvironment", None)
    env_root.parent = parent
    link_obj(env_root, col)

    # Dark Gothic back wall + altar desk with a riveted brass edge strip
    build_box(
        "Wall_Back", (0.0, 1.45, 0.3), (12.0, 0.20, 7.0), mats["wall"], env_root, col, bevel_w=0.0
    )
    build_box(
        "Altar_Desk",
        (0.0, 0.30, desk_z - 0.07),
        (10.0, 2.8, 0.14),
        mats["desk"],
        env_root,
        col,
        bevel_w=0.012,
    )
    build_box(
        "Altar_DeskBrassTrim",
        (0.0, -1.09, desk_z - 0.03),
        (10.0, 0.03, 0.045),
        mats["bronze"],
        env_root,
        col,
        bevel_w=0.004,
    )

    # Pilasters, conduit pipes and collars
    for px in (-3.2, -1.85, 1.85, 3.2):
        build_box(
            f"Pilaster_{px:.1f}",
            (px, 1.25, 0.4),
            (0.30, 0.34, 6.2),
            mats["wall"],
            env_root,
            col,
            bevel_w=0.018,
        )
        build_cylinder(
            f"Pipe_{px:.1f}",
            (px + 0.28, 1.12, 0.4),
            0.068,
            6.2,
            16,
            mats["gunmetal"],
            env_root,
            col,
            axis="Z",
            bevel_w=0.004,
        )
        for rz in (-0.7, 0.1, 0.9, 1.7):
            build_cylinder(
                f"PipeCollar_{px:.1f}_{rz}",
                (px + 0.28, 1.12, rz),
                0.088,
                0.065,
                16,
                mats["bronze"],
                env_root,
                col,
                axis="Z",
                bevel_w=0.003,
            )

    # Devotional candle clusters framing the plinth
    c_left = build_candle_cluster(
        "Candles_Left", (-1.42, -0.32, desk_z), mats, env_root, col, seed=7
    )
    c_right = build_candle_cluster(
        "Candles_Right", (1.42, -0.32, desk_z), mats, env_root, col, seed=19
    )

    # Steep top-side grazing lights give the brass its sheen; the front fill is diffuse-only so
    # it never reflects on the CRT glass.
    light_specs = [
        (
            "CathedralRim_L",
            (-2.6, -1.8, 3.2),
            (38.0, 0.0, -48.0),
            170.0,
            1.4,
            (0.95, 0.82, 0.66),
            True,
        ),
        ("BrassKey_R", (2.8, -1.6, 2.5), (42.0, 0.0, 54.0), 320.0, 1.6, (1.0, 0.74, 0.44), True),
        (
            "DiffuseFill_Front",
            (0.0, -4.2, 0.9),
            (78.0, 0.0, 0.0),
            58.0,
            2.8,
            (0.85, 0.80, 0.74),
            False,
        ),
        ("BackRim_Top", (0.0, 0.75, 2.3), (-34.0, 0.0, 0.0), 150.0, 2.2, (1.0, 0.80, 0.52), True),
    ]
    for lname, loc, rot, energy, size, color, vis_glossy in light_specs:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        if hasattr(ld, "spread"):
            ld.spread = math.radians(65.0) if vis_glossy else math.radians(110.0)
        lo = bpy.data.objects.new(lname, ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot)
        lo.visible_glossy = vis_glossy
        lo.parent = env_root
        link_obj(lo, col)

    _make_world()
    return env_root, c_left, c_right


def swap_screen_texture(
    screen_root,
    image_path: Path | None,
    bounce_col: tuple[float, float, float] = (0.24, 0.96, 0.50),
    bounce_energy: float = 14.0,
    strength: float = 1.45,
    tint_rgb: tuple[float, float, float] = (0.95, 1.0, 0.96),
    sequence: dict | None = None,
) -> None:
    """Re-skin an already built screen: new phosphor image and bounce light colour/energy."""
    stem = image_path.stem if image_path else "standby"
    for obj in screen_root.children_recursive:
        if obj.name.endswith("_CRT_Phosphor"):
            p_mat, _ = make_crt_materials(
                f"{screen_root.name}_{stem}",
                image_path=image_path,
                emission_strength=strength,
                tint_rgb=tint_rgb,
                sequence=sequence,
            )
            obj.data.materials[0] = p_mat
        elif obj.type == "LIGHT" and obj.name.endswith("_CRTBounce"):
            obj.data.color = bounce_col
            obj.data.energy = bounce_energy


def _screen_image(ctx: dict) -> Path | None:
    """CRT image: ``opts['screen_image']``, else the shot's glass texture when one is named."""
    opts = ctx.get("opts") or {}
    explicit = opts.get("screen_image")
    if explicit:
        png = Path(explicit)
        if not png.is_absolute():
            png = Path(ctx["repo_root"]) / png
        if png.is_file():
            return png
        print(f"[sets] mechanicus screen image {png} missing; standby phosphor")
        return None
    if opts.get("glass_ref") or getattr(ctx.get("setup"), "glass_ref", None):
        from sets.crt_glass import resolve_glass_png

        return resolve_glass_png(ctx)
    return None


def build(ctx: dict):
    """Build the screen (and shrine environment) under one ``MechanicusScreenSet`` root."""
    if not HAS_BPY:
        return None
    variant = variant_for_set_ref(ctx["set_ref"])
    opts = ctx.get("opts") or {}
    width, height = DEFAULT_SCREEN_SIZES[variant]
    desk_z = float(opts.get("desk_z", DEFAULT_DESK_Z))

    root = bpy.data.objects.new(ROOT_NAME, None)
    root["slate_set_layer"] = SET_LAYER
    link_obj(root)

    mats = build_material_library()
    if opts.get("shrine_env", True):
        env_root, _, _ = build_shrine_environment(mats, desk_z=desk_z, parent=root)
        env_root["slate_set_layer"] = f"{SET_LAYER}_env"
    image = _screen_image(ctx)
    sequence = (
        sequence_settings(
            image.name,
            int(ctx.get("frame_count", 1)),
            int(ctx.get("fps", 24)),
            float(ctx.get("start_s", 0.0)),
            force=bool(opts.get("glass_sequence")),
        )
        if image is not None
        else None
    )
    screen = build_mechanicus_screen(
        f"MechanicusScreen_{variant.capitalize()}",
        mats=mats,
        screen_w=width,
        screen_h=height,
        variant=variant,
        image_path=image,
        desk_z=desk_z,
        sequence=sequence,
    )
    screen.parent = root
    screen["slate_set_layer"] = f"{SET_LAYER}_screen"
    return root
