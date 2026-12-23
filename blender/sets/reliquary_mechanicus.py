"""``reliquary_mechanicus_v1``: the host-capable studio with a 3D brass Mechanicus screen.

Same station, layer cards and calibrated cast marks as ``reliquary_v1`` (art is reused via
``ART_REF_BY_SET``), but the flat painted bezel / ``crt_glass`` plane is replaced by the 3D
Mechanicus housing placed over the painted glass rect (``reliquary_math.host_screen_placement``).
The registry skips the ``crt_glass`` hook for this set. bpy imports are isolated so pytest can
import this module without Blender.
"""

from __future__ import annotations

from sets import mechanicus_screen as _screen
from sets import reliquary as _base

SET_REF = "reliquary_mechanicus_v1"
ART_REF = _base.SET_REF


def _soften_funnel(screen, cm) -> None:
    """Give the funnel a less metallic copy of its bronze, so its fill light can model it."""
    for obj in screen.children_recursive:
        if cm.FUNNEL_NAME_PART not in obj.name:
            continue
        mat = obj.data.materials[0].copy()  # the other bronze parts keep the shared material
        mat.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = (
            cm.MECHANICUS_FUNNEL_METALLIC
        )
        obj.data.materials[0] = mat


def build(ctx: dict):
    """Build the layer cards plus the 3D screen under one root; return the root."""
    root = _base.build({**ctx, "art_ref": ART_REF, "brass_housing": True})
    if root is None:
        return None
    root.name = "ReliquaryMechanicusSet"
    from sets.crt_glass import resolve_glass_png
    from slate_stage.sets import chapel_math as cm
    from slate_stage.sets.mechanicus_screen_math import sequence_settings
    from slate_stage.sets.reliquary_math import host_screen_placement

    place = host_screen_placement()
    opts = ctx.get("opts") or {}
    image = resolve_glass_png(ctx)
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
    mats = _screen.build_material_library()
    # this host copy only: the stand-alone mechanicus_screen_v1 keeps its tube glow
    filament = mats["tube_filament"].node_tree.nodes["Principled BSDF"]
    filament.inputs["Emission Strength"].default_value = cm.MECHANICUS_TUBE_FILAMENT_STRENGTH
    screen = _screen.build_mechanicus_screen(
        "MechanicusScreen_ReliquaryHost",
        mats=mats,
        screen_w=place["screen_w"],
        screen_h=place["screen_h"],
        variant="reliquary",
        image_path=image,
        location=place["center"],
        sequence=sequence,
    )
    screen.parent = root
    screen["slate_set_layer"] = "mechanicus_screen_host"
    _soften_funnel(screen, cm)
    return root
