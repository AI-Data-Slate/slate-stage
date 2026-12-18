"""Ferrum 2.5D cut-out rig: one armature in the card plane, one bone per moving card.

Implements the docs/RIGS.md contract (``CHANNELS``, ``build``, ``bake``). The
geometry/layout maths lives in ``slate_stage.rigs.ferrum_layout`` and is tested
without Blender; this module only translates the plan into bpy objects and
baked keyframes. No drivers, no expressions: the exported Action is plain keys.

``build(actor, art_dir, manifest, variant=None)`` reads the staging manifest's
named variant (staff by default, nostaff from ``CastEntry.rig_variant``), builds
region cards from the same source PNG, and parents each moving card to a bone.
``bake(root, plan, start_frame, variant=None)`` keys bone transforms and
emission/overlay channels; it clamps against ``slate_stage.perform.channels``
so STYLE_GUIDE §6 limits hold even for malformed performance artifacts.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from pathlib import Path

from slate_stage.perform.channels import CHANNEL_SPECS, clamp
from slate_stage.rigs.ferrum_layout import channel_plan, plan_layout
from slate_stage.rigs.manifest import RigManifest

from .cards import HAS_BPY, build_card, pyramid_fill

CHANNELS: tuple[str, ...] = tuple(CHANNEL_SPECS["ferrum"])

# Re-export for tests and Blender-side callers; keep one source of truth.
plan_layout = plan_layout
channel_plan = channel_plan

# Bone-name -> which SS-PERF channel drives its rotation (degrees).
_BONE_ROTATION = {
    "head": "head_tilt",
    "servo_upper": "servo_a",
    "servo_lower": "servo_b",
    "staff": "staff_tip",
}

# Bone-name -> which clamped channel drives its vertical location.
_BONE_LIFT = {"staff": "staff_lift"}

# Emission socket name prefix used for all custom-property keys.
_PROP_PREFIX = "ferrum_"

# Amber grille glow, set explicitly rather than relying on Blender defaults.
EMISSION_COLOR = (1.0, 0.45, 0.05, 1.0)
GRILLE_AMBER = (255, 130, 20)
# Speech values peak near 0.46; the Standard view transform of the show profile
# still needs a strong boost for a readable glow on dark bronze.
GRILLE_EMISSION_GAIN = 8.0
# The bottom-up fill is revealed in registered horizontal bands: the amber mask
# stays fixed on the real slat gaps while bands switch on from the bottom slat.
GRILLE_BANDS = 4
GRILLE_CHANNELS = tuple(f"grille_b{i}" for i in range(GRILLE_BANDS))
# Opt-in show calibrations (experiment, never a default). ``ep09_show`` is the
# Trial-B grille look: a darker linear emission colour tames the peak arch and
# spill, and the registered band fill runs ``min(1, fill_gain * value)`` so a
# peak (~0.46) reaches the upper slats. Performance values are never altered.
GRILLE_CALIBRATIONS = {
    "ep09_show": {
        "emission_color": (0.335, 0.093, 0.009, 1.0),
        "emission_gain": GRILLE_EMISSION_GAIN,
        "fill_gain": 1.95,
        # Weak drive (<= lo) keeps default fill so low values do not linger.
        "fill_ramp": (0.05, 0.2),
    }
}
# Environment opt-in for headless show renders (kwarg and root property win).
GRILLE_CALIBRATION_ENV = "SLATE_FERRUM_GRILLE_CALIBRATION"
# Overlay depth in -Y (toward camera); the grille must not be coplanar with head.
_CARD_DEPTH_Y = {"monocle_iris": -0.00025, "grille": -0.00035, "monocle_lid": -0.00050}

# Bone-local +Y is world up for a bone built head->tail along world +Z.
# Lift channels are vertical offsets; keep the mapping testable without bpy.
LIFT_UP_AXIS = 1


def _bpy_module():
    """Import bpy lazily; overridable in tests."""
    import bpy

    return bpy


def _bpy_objects():
    """Object registry accessor; overridable in tests."""
    return _bpy_module().data.objects


def _variant_rig(art_dir: Path, manifest: RigManifest, variant: str) -> dict:
    """Load the staged warp-rig JSON for the chosen variant."""
    selected = manifest.variants[variant]
    path = Path(art_dir) / Path(selected.rig_json).name
    return json.loads(path.read_text(encoding="utf-8"))


def _world_xy(pct: tuple[float, float], height_m: float, aspect: float) -> tuple[float, float]:
    """Rig percent -> card-plane world XY (y grows up, x grows right)."""
    x = (pct[0] / 100.0 - 0.5) * height_m * aspect
    z = (0.5 - pct[1] / 100.0) * height_m
    return x, z


def _plane_aspect(art_dir: Path, manifest: RigManifest, variant: str) -> float:
    """Width/height of the chosen source PNG; Pillow already staged it."""
    from PIL import Image

    path = Path(art_dir) / Path(manifest.variants[variant].png).name
    with Image.open(path) as image:
        width, height = image.size
    return width / height if height else 1.0


def _lift_location(amount: float) -> tuple[float, float, float]:
    """Vertical offset in bone-local space (local +Y == world up)."""
    loc = [0.0, 0.0, 0.0]
    loc[LIFT_UP_AXIS] = amount
    return tuple(loc)


FEATHER_PX_FRAC = 0.012  # soft mask edge, fraction of frame width
SERVO_RADIUS_PCT = 3.5  # servo link half-thickness, percent of frame width
_BODY_KNOCKOUT_CARDS = frozenset(
    {"head", "servo_upper", "servo_lower", "staff", "candle", "flame"}
)


def _card_mask(card, layout, size):
    """Soft silhouette-hugging mask for one moving card (None -> use its rect).

    Ellipse for head/candle/flame, capsule along the chain for the servo links.
    Moving only the shape (not the crop rectangle) stops straight-edged blocks
    of neighbouring mantle from travelling with the part.
    """
    from PIL import Image, ImageDraw, ImageFilter

    w, h = size
    rig = layout.rig
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    feather = FEATHER_PX_FRAC * w
    if card.name in ("head", "candle", "flame"):
        data = rig["regions"][card.name]
        cx, cy = (float(v) for v in data["c"])
        rx, ry = (float(v) for v in data["r"])
        draw.ellipse(
            (
                (cx - rx) / 100.0 * w - feather, (cy - ry) / 100.0 * h - feather,
                (cx + rx) / 100.0 * w + feather, (cy + ry) / 100.0 * h + feather,
            ),
            fill=255,
        )
    elif card.name in ("servo_upper", "servo_lower"):
        chain = "servo" if card.name == "servo_upper" else "servo_tip"
        pts = [(float(x) / 100.0 * w, float(y) / 100.0 * h) for x, y in rig["chains"][chain]]
        radius = SERVO_RADIUS_PCT / 100.0 * w
        draw.line(pts, fill=255, width=round(2 * radius), joint="curve")
        for x, y in pts:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    else:
        x0, y0, x1, y1 = card.crop
        draw.rectangle(
            (x0 / 100.0 * w, y0 / 100.0 * h, x1 / 100.0 * w, y1 / 100.0 * h), fill=255
        )
    return mask.filter(ImageFilter.GaussianBlur(max(1.0, feather * 0.6)))


def _body_knockout_png(src: Path, layout, dest: Path) -> Path:
    """Body card with moving shapes replaced by a smooth backing fill.

    The moving cards draw the true pixels on top; where they slide away the
    body shows a diffused neighbour colour (never a transparent hole, never a
    duplicated staff/servo). Alpha inside a shape is limited to the original
    silhouette so the rest-pose outline is unchanged.
    """
    from PIL import Image, ImageChops

    src, dest = Path(src), Path(dest)
    with Image.open(src) as image:
        rgba = image.convert("RGBA")
    w, h = rgba.size
    hole = Image.new("L", (w, h), 0)
    for card in layout.cards:
        if card.name in _BODY_KNOCKOUT_CARDS:
            core = _card_mask(card, layout, (w, h)).point(
                [255 if v >= 250 else 0 for v in range(256)]
            )
            hole = ImageChops.lighter(hole, core)
    orig_alpha = rgba.getchannel("A")
    outside = rgba.copy()
    outside.putalpha(ImageChops.multiply(orig_alpha, ImageChops.invert(hole)))
    backing = pyramid_fill(outside)
    # Coverage below ~50% means the shape sat over empty space (e.g. the staff
    # or servo against the background): keep that transparent so no ghost of
    # the moved part is left behind; above it, ramp quickly to opaque.
    coverage = backing.getchannel("A").point(
        [0 if v < 128 else min(255, round((v - 128) * 3.5)) for v in range(256)]
    )
    limited = ImageChops.multiply(orig_alpha, coverage)
    final_alpha = Image.composite(limited, orig_alpha, hole)
    result = Image.composite(backing, rgba, hole)
    result.putalpha(final_alpha)
    dest.parent.mkdir(parents=True, exist_ok=True)
    result.save(dest)
    return dest


def _feathered_card_png(src: Path, card, layout, dest: Path) -> Path:
    """Source art whose alpha follows the card's soft silhouette mask."""
    from PIL import Image, ImageChops

    src, dest = Path(src), Path(dest)
    with Image.open(src) as image:
        rgba = image.convert("RGBA")
    mask = _card_mask(card, layout, rgba.size)
    rgba.putalpha(ImageChops.multiply(rgba.getchannel("A"), mask))
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(dest)
    return dest


def _lens_layer(src, rig, name):
    """The head owns the painted glass and rim. Only modulate the interior."""
    from PIL import Image, ImageDraw, ImageFilter
    with Image.open(src) as image:
        w, h = image.size
    x, y = rig['points']['monocle']
    x, y = w*x/100, h*y/100
    lid = name == 'monocle_lid'
    radius = h*rig['sizes']['monocle_glass']/200
    color = (27, 14, 8, 0) if lid else (242, 127, 34, 0)
    mask = Image.new('L', (w,h), 0)
    ImageDraw.Draw(mask).ellipse((x-radius,y-radius,x+radius,y+radius),fill=240 if lid else 78)
    layer = Image.new('RGBA', (w,h),color)
    layer.putalpha(mask.filter(ImageFilter.GaussianBlur(radius*(.065 if lid else .24))))
    dest = src.with_name(f"{src.stem}_{name}.png")
    layer.save(dest)
    return dest


def _grille_layer(src, rig):
    """Amber emission layer: only the dark slat gaps inside the grille box."""
    import math

    from PIL import Image, ImageChops

    src = Path(src)
    with Image.open(src) as image:
        rgba = image.convert("RGBA")
    w, h = rgba.size
    bx0, by0, bx1, by1 = rig["boxes"]["grille"]
    x0, y0 = max(0, int(w * bx0 / 100)), max(0, int(h * by0 / 100))
    x1, y1 = min(w, int(w * bx1 / 100)), min(h, int(h * by1 / 100))
    bw, bh = x1 - x0, y1 - y0
    layer = Image.new("RGBA", (w, h), (*GRILLE_AMBER, 0))
    if bw > 1 and bh > 1:
        lum = rgba.crop((x0, y0, x1, y1)).convert("L")
        hist, acc, p95 = lum.histogram(), 0, 255
        for level, count in enumerate(hist):
            acc += count
            if acc >= 0.95 * bw * bh:
                p95 = level
                break
        lut = [
            int(255 * min(1.0, max(0.0, 1.5 - 2.6 * v / (p95 + 1e-6))) ** 1.4)
            for v in range(256)
        ]
        gaps = lum.point(lut)
        taper = Image.new("L", (bw, 1))
        taper.putdata([
            int(255 * max(0.0, math.sin(math.pi * i / (bw - 1))) ** 0.5) for i in range(bw)
        ])
        feather = Image.new("L", (1, bh))
        edge = max(1, bh // 8)
        feather.putdata([
            int(255 * min(1.0, (min(j, bh - 1 - j) + 0.5) / edge)) for j in range(bh)
        ])
        gaps = ImageChops.multiply(gaps, taper.resize((bw, bh)))
        gaps = ImageChops.multiply(gaps, feather.resize((bw, bh)))
        gaps = ImageChops.multiply(gaps, rgba.getchannel("A").crop((x0, y0, x1, y1)))
        alpha = Image.new("L", (w, h), 0)
        alpha.paste(gaps, (x0, y0))
        layer.putalpha(alpha)
    dest = src.with_name(f"{src.stem}_grille.png")
    layer.save(dest)
    return dest


def build(actor, art_dir: Path, manifest: RigManifest, variant: str | None = None):
    """Build the Ferrum rig root object (or None when bpy is unavailable)."""
    if not HAS_BPY:
        return None
    bpy = _bpy_module()

    chosen = variant or next(iter(manifest.variants), None)
    if chosen is None or chosen not in manifest.variants:
        raise ValueError(f"unknown Ferrum variant {chosen!r}")
    rig = _variant_rig(Path(art_dir), manifest, chosen)
    layout = plan_layout(rig, chosen)
    aspect = _plane_aspect(Path(art_dir), manifest, chosen)
    height_m = manifest.height_m

    root = bpy.data.objects.new(f"{actor}_RIG", None)
    bpy.context.collection.objects.link(root)
    root["slate_rig"] = "adept_v3"
    root["ferrum_variant"] = chosen
    root["ferrum_height_m"] = height_m

    # One armature in the card plane (XZ), with one bone per moving card.
    arm_data = bpy.data.armatures.new(f"{actor}_armature")
    arm = bpy.data.objects.new(f"{actor}_armature", arm_data)
    bpy.context.collection.objects.link(arm)
    arm.parent = root
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    # Cards stand on the ground (hem at z ~ 0) and are lifted by one bone
    # length for the bone-parent tail offset plus another for the compensation
    # in their location; bone heads must sit at the cards' real pivots or every
    # rotation swings the part about a point ~1 m below it (servo_a at 8 deg
    # moved ~170 px instead of ~20 px).
    bone_len = height_m * 0.04
    card_lift = (layout.pivots["body"][1] - 50.0) / 100.0 * height_m + 2.0 * bone_len
    for bone_spec in layout.bones:
        bone = arm_data.edit_bones.new(bone_spec.name)
        x, z = _world_xy(bone_spec.pivot, height_m, aspect)
        z += card_lift
        bone.head = (x, 0.0, z)
        bone.tail = (x, 0.0, z + height_m * 0.04)
        if bone_spec.parent:
            bone.parent = arm_data.edit_bones[bone_spec.parent]
            bone.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    root["ferrum_armature"] = arm.name

    png = Path(art_dir) / Path(manifest.variants[chosen].png).name
    body_png = _body_knockout_png(
        png, layout, Path(art_dir) / f"{png.stem}_body_knockout.png",
    )
    overlay_names: list[str] = []
    pivots = layout.pivots
    hem_rest_center = (
        (pivots["body"][1] - 50.0) / 100.0 * height_m
        + arm.data.bones["body"].length
    )
    grille_png = _grille_layer(png, rig)
    pieces = []
    for card in layout.cards:
        if card.name == "grille":
            pieces.extend(
                (card, name, crop, band)
                for name, crop, band in _grille_bands(card, rig)
            )
        else:
            pieces.append((card, card.name, card.crop, None))
    for card, piece_name, piece_crop, band in pieces:
        pivot = layout.pivots[card.pivot_name]
        if card.name in ('monocle_iris','monocle_lid'):
            card_png = _lens_layer(png, rig, card.name)
            pivot = layout.pivots['monocle_iris']
        elif card.name == "grille":
            card_png = grille_png
        elif card.name == "body":
            card_png = body_png
        elif card.name in _BODY_KNOCKOUT_CARDS:
            card_png = _feathered_card_png(
                png, card, layout, Path(art_dir) / f"{png.stem}_{card.name}_feather.png"
            )
        else:
            card_png = png
        obj = build_card(
            f"{actor}_{piece_name}",
            card_png,
            height_m,
            origin_pct=pivot,
            uv_crop=piece_crop,
        )
        if obj is None:
            raise RuntimeError(f"could not build Ferrum card {piece_name}")
        # Bone parenting supplies the bone transform; cancel the bone's rest
        # matrix so the authored XZ mesh stays upright at rest. Without this
        # the bone's local +Y (world +Z) maps mesh local Z into depth and the
        # cards lie flat on the ground (reviewer round 2 blocker).
        obj.parent = arm
        obj.parent_type = "BONE"
        obj.parent_bone = card.pivot_name
        # BONE-parented children are evaluated from the bone tail in bone
        # space. Cancel the rest matrix so the authored XZ mesh stays upright
        # and at its exact rest position; bone deltas (rotation/lift) still
        # move the card about its pivot. The card's mesh is authored relative
        # to its rig-percent pivot, so place it at the CENTER OF ITS UV CROP
        # in the full source frame: regional cards must overlay the body
        # pixel-for-pixel at rest, or the extra alpha breaks the silhouette.
        bone = arm.data.bones[card.pivot_name]
        obj.matrix_parent_inverse = bone.matrix_local.inverted()
        pivot_x, pivot_y = pivot
        # With the bone's rest matrix cancelled, the mesh's local centre is
        # ((crop centre - pivot)/100 * frame) and location shifts it into the
        # full-frame coordinate system where the body card already sits.
        obj.location = (
            (pivot_x / 100.0 - 0.5) * height_m * aspect,
            _CARD_DEPTH_Y.get(card.name, obj.location.y),
            (hem_rest_center + (50.0 - pivot_y) / 100.0 * height_m),
        )
        obj["slate_card"] = card.name
        obj["slate_channel"] = card.channel or ""
        obj["ferrum_z"] = card.z_order
        # Emission overlays start at the documented rest strength. Materials
        # are keyed directly in bake() (no drivers), so the mask animates.
        if card.channel in ("grille", "monocle_iris", "monocle_lid"):
            obj[f"{_PROP_PREFIX}{card.channel}"] = CHANNEL_SPECS["ferrum"][card.channel][
                "rest"
            ]
            obj["ferrum_emission_channel"] = card.channel
            overlay_names.append(obj.name)
            if band is not None:
                _configure_well(obj, band)
                obj["slate_channel"] = GRILLE_CHANNELS[band]
                obj["ferrum_grille_band"] = band
                rest = CHANNEL_SPECS["ferrum"]["grille"]["rest"]
                obj.scale = (1.0, 1.0, _band_scale(band, rest))
            if card.channel == "monocle_lid":
                rest_open = _shutter_opacity(CHANNEL_SPECS["ferrum"]["monocle_lid"]["rest"])
                for material in obj.data.materials:
                    _shutter_factor(material, rest_open)
            if card.channel == "grille":
                for material in obj.data.materials:
                    if material and material.use_nodes:
                        # Keep Cycles from sampling the wells as mesh lights.
                        if hasattr(material, "cycles"):
                            material.cycles.emission_sampling = "NONE"
                        principled = material.node_tree.nodes.get("Principled BSDF")
                        if principled and "Emission Color" in principled.inputs:
                            principled.inputs["Emission Color"].default_value = (
                                EMISSION_COLOR
                            )
                        if principled and "Emission Strength" in principled.inputs:
                            principled.inputs["Emission Strength"].default_value = 0.0
    # Scope overlay collection to this actor's root, not all of bpy.data.
    root["ferrum_overlay_names"] = overlay_names
    return root


def _configure_well(obj, band: int) -> None:
    """Separate adjacent wells in depth and exclude them from scene lighting."""
    obj.location.y = _CARD_DEPTH_Y["grille"] - band * 0.0004
    obj.visible_camera = True
    obj.visible_diffuse = obj.visible_glossy = obj.visible_transmission = False
    obj.visible_volume_scatter = obj.visible_shadow = False


def _grille_bands(card, rig):
    """Split the grille card into registered bottom-up bands: (name, crop, index)."""
    cx0, cy0, cx1, cy1 = card.crop
    bx0, by0, bx1, by1 = rig["boxes"]["grille"]
    by0, by1 = max(cy0, by0), min(cy1, by1)
    step = (by1 - by0) / GRILLE_BANDS
    bands = []
    for k in range(GRILLE_BANDS):
        top = by1 - (k + 1) * step
        bottom = by1 - k * step
        # Edge bands also own the card margin; alpha is zero there anyway.
        if k == GRILLE_BANDS - 1:
            top = cy0
        if k == 0:
            bottom = cy1
        name = "grille" if k == 0 else f"grille_b{k}"
        bands.append((name, (cx0, top, cx1, bottom), k))
    return bands


def resolve_grille_calibration(name, root_props) -> dict | None:
    """Return the opted-in calibration, or ``None`` (default semantics).

    Precedence: explicit ``name`` argument (``""`` forces default), then the
    root's ``ferrum_grille_calibration`` property, then the environment.
    """
    if name is None:
        name = root_props.get("ferrum_grille_calibration") or os.environ.get(
            GRILLE_CALIBRATION_ENV
        )
    if not name:
        return None
    try:
        return GRILLE_CALIBRATIONS[name]
    except KeyError:
        raise ValueError(f"unknown Ferrum grille calibration {name!r}") from None


def _calibrated_fill(value: float, calibration: dict | None) -> float:
    """Band-fill level for a grille value; identity unless calibrated."""
    if calibration is None:
        return value
    # Weak drive keeps the default fill (no afterglow lift); the gain eases in
    # across ``fill_ramp`` and is full above it. Zero stays exactly zero.
    lo, hi = calibration["fill_ramp"]
    t = min(1.0, max(0.0, (value - lo) / (hi - lo)))
    ease = t * t * (3.0 - 2.0 * t)
    return min(1.0, value * (1.0 + (calibration["fill_gain"] - 1.0) * ease))


def _band_scale(band: int, value: float) -> float:
    """Band k is shown (scale 1) once the fill passes its lower edge, else collapsed."""
    return 1.0 if value * GRILLE_BANDS > band + 1e-9 else 1e-4


def _shutter_opacity(value: float) -> float:
    """Partial blinks stay translucent; full occlusion only at closure."""
    return value**2.5 if value < 0.95 else 1.0


def _shutter_factor(material, opacity: float):
    """Get/create the lid's ``Shutter opacity`` multiplier on its alpha and set it.

    Called at build time with the rest value so an unbaked lid is open (the
    dark shutter texture is near-opaque on its own), and again from bake().
    """
    if material is None or not material.use_nodes:
        return None
    tree = material.node_tree
    principled = tree.nodes.get("Principled BSDF")
    if principled is None or "Alpha" not in principled.inputs:
        return None
    alpha_in = principled.inputs["Alpha"]
    factor = tree.nodes.get("Shutter opacity")
    if factor is None:
        if not alpha_in.links:
            return None
        factor = tree.nodes.new("ShaderNodeMath")
        factor.name = "Shutter opacity"
        factor.operation = "MULTIPLY"
        tree.links.new(alpha_in.links[0].from_socket, factor.inputs[0])
        tree.links.new(factor.outputs[0], alpha_in)
    factor.inputs[1].default_value = opacity
    return factor


def _overlay_names(root) -> list[str]:
    """Overlay names bound to this actor only (never a second Ferrum)."""
    try:
        names = root.get("ferrum_overlay_names", [])
    except AttributeError:
        return []
    if isinstance(names, (list, tuple)):
        return list(names)
    return []


def _bone_for(root, bone_name: str):
    """Return a keyable bone by name from dict fakes or the Blender armature."""
    bones = getattr(root, "bones", None)
    if isinstance(bones, dict):
        return bones.get(bone_name)
    # Production path: resolve the armature's pose bone by name.
    try:
        objects = _bpy_objects()
    except ImportError:
        return None
    arm_name = None
    with contextlib.suppress(AttributeError):
        arm_name = root.get("ferrum_armature")
    if not arm_name:
        return None
    armature = objects.get(arm_name)
    if armature is None or bone_name not in armature.pose.bones:
        return None
    return armature.pose.bones[bone_name]


def _set_rotation(root, bone_name: str, degrees: float, frame: int) -> None:
    """Key a bone's Z rotation (radians) for a clamped channel value."""
    bone = _bone_for(root, bone_name)
    if bone is None:
        return
    bone.rotation_mode = "XYZ"
    bone.rotation_euler = (0.0, 0.0, math.radians(degrees))
    bone.keyframe_insert(data_path="rotation_euler", frame=frame)


def _set_lift(root, bone_name: str, amount: float, frame: int) -> None:
    """Key a bone's vertical offset for a clamped lift channel."""
    bone = _bone_for(root, bone_name)
    if bone is None:
        return
    bone.location = _lift_location(amount)
    bone.keyframe_insert(data_path="location", frame=frame)


class _SimpleCurve:
    """Duck-typed F-curve used to test interpolation without bpy."""

    keyframe_points: list = []


class _SimpleKey:
    interpolation = "BEZIER"


def _set_interpolation(curve, mode: str) -> None:
    """Force sample-and-hold on every key of a curve; no Bezier overshoot."""
    for key in getattr(curve, "keyframe_points", ()):
        key.interpolation = mode


def _action_curves(action):
    """F-curves from classic (<=4.3) or slotted (4.4+) Blender actions."""
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return [
        fc
        for layer in getattr(action, "layers", [])
        for strip in getattr(layer, "strips", [])
        for bag in getattr(strip, "channelbags", [])
        for fc in getattr(bag, "fcurves", [])
    ]


def _apply_interpolation(root) -> None:
    """Set CONSTANT on all keyed curves of the armature and root actions."""
    try:
        _bpy_module()
    except ImportError:
        return
    arm_name = root.get("ferrum_armature") if hasattr(root, "get") else None
    objects = [obj for obj in (_bpy_objects().get(arm_name),) if obj]
    objects.append(root)
    overlay_names = _overlay_names(root)
    for obj in objects:
        animation = getattr(obj, "animation_data", None)
        action = getattr(animation, "action", None) if animation else None
        if action is not None:
            for curve in _action_curves(action):
                _set_interpolation(curve, "CONSTANT")
    # Node socket keys live on the material's node tree, not the material.
    for name in overlay_names:
        overlay = _bpy_objects().get(name)
        if overlay is None:
            continue
        overlay_animation = getattr(overlay, "animation_data", None)
        overlay_action = (
            getattr(overlay_animation, "action", None) if overlay_animation else None
        )
        if overlay_action is not None:
            for curve in _action_curves(overlay_action):
                _set_interpolation(curve, "CONSTANT")
        for material in getattr(getattr(overlay, "data", None), "materials", ()):
            tree = getattr(material, "node_tree", None)
            animation = getattr(tree, "animation_data", None) if tree else None
            action = getattr(animation, "action", None) if animation else None
            if action is None:
                continue
            for curve in _action_curves(action):
                _set_interpolation(curve, "CONSTANT")


def _overlay_channel(obj, explicit) -> str | None:
    channel = obj.get("ferrum_emission_channel")
    if channel == "grille":
        band = obj.get("ferrum_grille_band")
        if band is not None and f"grille_b{band}" in explicit:
            return f"grille_b{band}"
    return channel


def _key_emission(
    root,
    channel: str,
    keyed_frames: list[tuple[int, float]],
    calibration: dict | None = None,
    explicit: frozenset[str] = frozenset(),
) -> None:
    """Key Principled emission strength on this actor's overlay materials.

    Grille's 0..1 fill drives its mask bottom-up through emission strength.
    A fully closed monocle lid hides the *iris* overlay (which would otherwise
    show through), leaving the lid card visible. No drivers or expressions:
    these are plain material keyframes.
    """
    names = _overlay_names(root)
    if not names:
        return
    objects = _bpy_objects()
    for name in names:
        obj = objects.get(name)
        if obj is None or _overlay_channel(obj, explicit) != channel:
            continue
        for material in obj.data.materials:
            principled = None
            if material and material.use_nodes:
                principled = material.node_tree.nodes.get("Principled BSDF")
            if principled is None:
                continue
            socket = principled.inputs.get("Emission Strength")
            if socket is None:
                continue
            gain = GRILLE_EMISSION_GAIN
            if channel == "grille" or channel in explicit:
                # Always set the colour so opting out of a prior calibrated bake
                # restores the default instead of leaving the old tint behind.
                colour = principled.inputs.get("Emission Color")
                if calibration is not None:
                    gain = calibration["emission_gain"]
                    if colour is not None:
                        colour.default_value = calibration["emission_color"]
                elif colour is not None:
                    colour.default_value = EMISSION_COLOR
            for frame, value in keyed_frames:
                if channel == "monocle_lid":
                    socket.default_value = 0.3
                elif channel == "grille" or channel in explicit:
                    socket.default_value = value * gain
                else:
                    socket.default_value = value
                socket.keyframe_insert(data_path="default_value", frame=frame)
                if channel == "monocle_lid":
                    factor = _shutter_factor(material, _shutter_opacity(value))
                    if factor is not None:
                        factor.inputs[1].keyframe_insert(data_path="default_value", frame=frame)
        if channel == "monocle_lid":
            # The lid covers the iris when fully closed; hide the iris, not
            # the lid itself.
            for iris_name in _overlay_names(root):
                iris = objects.get(iris_name)
                if (
                    iris is None
                    or iris.get("ferrum_emission_channel") != "monocle_iris"
                ):
                    continue
                for frame, value in keyed_frames:
                    iris.hide_render = value >= 0.95
                    iris.keyframe_insert(data_path="hide_render", frame=frame)


def _key_overlay_scale(
    root,
    channel: str,
    keyed_frames: list[tuple[int, float]],
    calibration: dict | None = None,
    explicit: frozenset[str] = frozenset(),
) -> None:
    """Key the overlay card's scale (a GLB-exportable facial performance channel).

    The shutter and iris contract concentrically about the glass. Object
    scale survives the production GLB export; material sockets alone do not.
    """
    names = _overlay_names(root)
    if not names:
        return
    objects = _bpy_objects()
    for name in names:
        obj = objects.get(name)
        if obj is None or _overlay_channel(obj, explicit) != channel:
            continue
        band = obj.get("ferrum_grille_band") if channel == "grille" else None
        for frame, value in keyed_frames:
            if channel in explicit:
                # A well controls intensity, not the height of the whole stack.
                scale = (1.0, 1.0, 1.0 if value > 0 else 1e-4)
            elif band is not None:
                fill = _calibrated_fill(value, calibration)
                scale = (1.0, 1.0, _band_scale(band, fill))
            elif channel == "grille":
                scale = (1.0, 1.0, max(value, 1e-4))
            elif channel == "monocle_iris":
                s = 0.5 + 0.5 * value
                scale = (s, 1.0, s)
            else:  # monocle_lid
                s = 0.92 + 0.08 * value
                scale = (s, 1.0, s)
            obj.scale = scale
            obj.keyframe_insert(data_path="scale", frame=frame)


def bake(
    root,
    plan: dict[str, list[tuple[int, float]]],
    start_frame: int,
    variant: str | None = None,
    grille_calibration: str | None = None,
) -> None:
    """Bake SS-PERF channel curves onto bones and emission/overlay properties.

    ``plan`` maps channel names to ``[(video_frame, value), ...]``. Render frame
    ``video_frame - start_frame + 1`` matches the director/ops_perform mapping.
    The ``variant`` argument is optional; when omitted it is read from the
    root's ``ferrum_variant`` custom property (default ``staff``).
    """
    if root is None:
        return
    if variant is None:
        try:
            variant = root.get("ferrum_variant", "staff")
        except AttributeError:
            variant = "staff"
    is_staff = variant == "staff"
    try:
        calibration = resolve_grille_calibration(grille_calibration, root)
    except AttributeError:  # root without .get(): default semantics
        calibration = resolve_grille_calibration(grille_calibration, {})

    # Route both socket and scale keys to the same wells. An explicit curve
    # replaces (rather than competes with) the legacy fill on that well only.
    explicit = frozenset(ch for ch in GRILLE_CHANNELS if plan.get(ch))
    # Each channel is a step curve: sample-and-hold from its documented rest.
    for channel in CHANNELS:
        keys = plan.get(channel, [])
        if not keys:
            continue
        rest = CHANNEL_SPECS["ferrum"][channel]["rest"]
        keyed_frames: list[tuple[int, float]] = []
        for video_frame, raw in sorted(keys, key=lambda kv: kv[0]):
            render_frame = int(video_frame) - int(start_frame) + 1
            current = clamp(channel, float(raw), "ferrum")
            keyed_frames.append((render_frame, current))

        if channel in _BONE_ROTATION.values():
            bone_name = next(
                name for name, ch in _BONE_ROTATION.items() if ch == channel
            )
            if bone_name == "staff" and not is_staff:
                continue
            for frame, value in keyed_frames:
                _set_rotation(root, bone_name, value, frame)
        if channel in _BONE_LIFT.values():
            bone_name = next(name for name, ch in _BONE_LIFT.items() if ch == channel)
            if bone_name == "staff" and not is_staff:
                continue
            # staff_lift is documented as a fraction of character height,
            # not metres. Scale by the rig height so 0.018 == 1.8% of 2.2 m.
            try:
                height_m = float(root.get("ferrum_height_m", 2.2))
            except AttributeError:
                height_m = 2.2
            for frame, value in keyed_frames:
                _set_lift(root, bone_name, value * height_m, frame)

        # Emission/overlay channels and head_lift are also exposed as custom
        # properties for the director/QA inspector, but the visible motion is
        # keyed on bones below (no drivers, no orphan properties).
        final = keyed_frames[-1][1] if keyed_frames else float(rest)
        for frame, value in keyed_frames:
            root[f"{_PROP_PREFIX}{channel}"] = value
            root.keyframe_insert(
                data_path=f'["{_PROP_PREFIX}{channel}"]', frame=frame
            )
        root[f"{_PROP_PREFIX}{channel}"] = final
        if channel in ("grille", "monocle_iris", "monocle_lid") or channel in explicit:
            _key_emission(root, channel, keyed_frames, calibration, explicit)
            _key_overlay_scale(root, channel, keyed_frames, calibration, explicit)

    # head_lift is a speech channel: word onsets lift the head and shorten
    # the visible hem. Both must reach bones, not just an orphan property.
    # channel_plan needs only layout.variant, so a lightweight stand-in works.
    head_keys = plan.get("head_lift", [])
    if head_keys:
        class _VariantOnly:
            variant = "staff" if is_staff else "nostaff"

        layout = _VariantOnly()
        rest_values = {
            name: spec["rest"] for name, spec in CHANNEL_SPECS["ferrum"].items()
        }
        for video_frame, raw in sorted(head_keys, key=lambda kv: kv[0]):
            effective = dict(rest_values)
            effective["head_lift"] = clamp("head_lift", float(raw), "ferrum")
            mapped = channel_plan(layout, effective)
            frame = int(video_frame) - int(start_frame) + 1
            # Positive head_lift raises the head; body_hem is negative and
            # shortens the visible hem (breath/lean).
            _set_lift(root, "head", mapped["head_lift"] * 0.02, frame)
            _set_lift(root, "body", mapped["body_hem"] * 0.02, frame)
            root["ferrum_body_hem"] = mapped["body_hem"]
            root.keyframe_insert(data_path='["ferrum_body_hem"]', frame=frame)

    _apply_interpolation(root)
