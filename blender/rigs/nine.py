"""Nine Mk III R045 2.5D rig (bpy glue; pure pose math is pytest-testable).

Layer plan (``slate_stage.rigs.nine_layout``) reads the approved warp rig:
skull card, jaw region card clipped above the waist so the baked scroll never
moves with the jaw, a scroll card for secondary sway, and emission quads for
the optic and cranium candle. An Armature in the card plane drives the jaw
bone about ``jaw_hinge``; the rest pose is pixel-faithful to R045.png.

Channel mapping (SS-PERF, docs/PERFORMANCE_FORMAT.md):
- jaw 0..1 -> +8 deg about the hinge (the warp rig's ``gain: 8`` degrees,
  clockwise in image space = positive world Y for cards in the XZ plane;
  verified with an exaggerated render). The jaw card rotates about world Y;
  the exported bone mirrors it about local X (which points towards -Y);
- optic 0..1 -> emission strength 0..2 (warp rig ``eye_glow`` range max);
- hover -> root bob in world units (clamped +/-0.5);
- tilt -> root Y rotation clamped to +/-5 deg about the feet pivot;
- push -> uniform scale 1.0..1.05 (scale.x is always > 0, never mirrored);
- scroll sway -> -0.25 * tilt + hover, capped at +/-1.2 deg: a small,
  deterministic secondary rotation derived from the baked hover/tilt curves.

No drivers or expressions: bake() writes plain per-frame keys for glTF.
Depth uses world Y (camera at -Y): scroll sits behind the skull, jaw in
front, emission quads closest. Static skull has both jaw and scroll pixels
cut out; the moving cards are the only source of those pixels.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path

from slate_stage.rigs.manifest import RigManifest
from slate_stage.rigs.nine_layout import (
    card_world_point,
    clamp_channel,
    emission_quads,
    jaw_angle_deg,
    layout_for_rig,
    push_scale,
    scroll_sway_deg,
)

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pytest / non-Blender import
    bpy = None  # type: ignore[assignment]
    HAS_BPY = False

CHANNELS = ("jaw", "optic", "hover", "tilt", "push")
GAIN_DEFAULT = 8.0
EYE_GLOW_MAX = 2.0
EMISSION_KEY_PATH = (
    'nodes["Principled BSDF"].inputs["Emission Strength"].default_value'
)


@dataclass(frozen=True)
class Pose:
    jaw: float
    optic: float
    hover: float
    tilt_deg: float
    push: float
    jaw_angle_deg: float
    scroll_deg: float


def _held_value(
    keys: list[tuple[int, float]], video_frame: int, rest: float
) -> float:
    frames = [k for k, _ in keys]
    idx = bisect.bisect_right(frames, video_frame) - 1
    return float(keys[idx][1]) if idx >= 0 else rest


def pose_for_frame(
    plan: dict[str, list[tuple[int, float]]],
    start_frame: int,
    frame: int,
    gain: float = GAIN_DEFAULT,
) -> Pose:
    """Sample the baked channel plan at a render frame (1 = start_frame)."""
    video_frame = start_frame + frame - 1
    jaw = clamp_channel("jaw", _held_value(plan.get("jaw", []), video_frame, 0.0))
    optic = clamp_channel("optic", _held_value(plan.get("optic", []), video_frame, 0.0))
    hover = clamp_channel("hover", _held_value(plan.get("hover", []), video_frame, 0.0))
    tilt = clamp_channel("tilt", _held_value(plan.get("tilt", []), video_frame, 0.0))
    push = push_scale(_held_value(plan.get("push", []), video_frame, 1.0))
    return Pose(
        jaw=jaw,
        optic=optic,
        hover=hover,
        tilt_deg=tilt,
        push=push,
        jaw_angle_deg=jaw_angle_deg(jaw, gain),
        scroll_deg=scroll_sway_deg(tilt, hover),
    )


def scale_from_push(value: float) -> tuple[float, float, float]:
    """Uniform, always-positive scale from a push channel value."""
    s = push_scale(value)
    return (s, s, s)


def emission_strength(optic: float) -> float:
    """Map 0..1 optic to the warp rig eye_glow range (0..2)."""
    return clamp_channel("optic", optic) * EYE_GLOW_MAX


def _ellipse_mask(
    size: tuple[int, int],
    region: dict,
    *,
    inside: bool,
    steps: int = 6,
    feather: float = 0.06,
):
    """Build an L mask for an ellipse, with a soft feathered boundary.

    ``inside=True`` keeps the ellipse opaque (jaw card); ``inside=False``
    cuts it out (static skull layer). Drawing nested ellipses from far to
    near gives a deterministic feather without external dependencies.
    """
    from PIL import Image, ImageDraw

    cx, cy = region["c"]
    rx, ry = region["r"]
    w, h = size
    mask = Image.new("L", size, 0 if inside else 255)
    draw = ImageDraw.Draw(mask)
    for i in range(steps + 1):
        # Outer ring first; the final step fills the target ellipse.
        grow = 1.0 + (steps - i) / steps * feather
        box = (
            round((cx - rx * grow) / 100 * w),
            round((cy - ry * grow) / 100 * h),
            round((cx + rx * grow) / 100 * w),
            round((cy + ry * grow) / 100 * h),
        )
        # Keep mode: outer ring transparent, inner ellipse opaque; cut mode
        # is the inverse.
        alpha = round(255 * i / steps) if inside else round(255 * (steps - i) / steps)
        draw.ellipse(box, fill=alpha)
    return mask


def skull_masked_png(src: Path, rig: dict, dest: Path, size: tuple[int, int]) -> Path:
    """Derive the static skull PNG with jaw AND scroll pixels removed.

    The jaw ellipse is cut so the moving jaw card does not reveal a duplicate
    static jaw. The whole waist..hem band is cut because the scroll card sways
    independently: leaving it on the skull layer leaves a static ghost behind
    every sway. The moving cards are the only source of those pixels.
    """
    from PIL import Image, ImageChops, ImageDraw

    src, dest = Path(src), Path(dest)
    alpha = _ellipse_mask(size, rig["regions"]["jaw"], inside=False)
    w, h = size
    waist = round(float(rig["levels"]["waist"]) / 100 * h)
    band = Image.new("L", size, 255)
    ImageDraw.Draw(band).rectangle((0, waist, w - 1, h - 1), fill=0)
    alpha = ImageChops.multiply(alpha, band)
    with Image.open(src) as image:
        rgba = image.convert("RGBA")
    rgba.putalpha(ImageChops.multiply(rgba.getchannel("A"), alpha))
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(dest)
    return dest


def jaw_masked_png(src: Path, rig: dict, dest: Path, size: tuple[int, int]) -> Path:
    """Derive the jaw card PNG: only the clipped ellipse stays opaque.

    ``build_card`` crops a rectangle from the PNG. Without this mask the
    rectangle's corners carry skull pixels that rotate in front of the static
    skull, producing a visible seam at the jaw hinge.
    """
    from PIL import Image, ImageChops, ImageDraw

    src, dest = Path(src), Path(dest)
    alpha = _ellipse_mask(size, rig["regions"]["jaw"], inside=True)
    region = rig["regions"]["jaw"]
    w, h = size
    # The baked scroll starts at the waist; keep jaw pixels strictly above it.
    waist = round(float(rig["levels"]["waist"]) / 100 * h)
    bottom = min(
        round((region["c"][1] + region["r"][1]) / 100 * h),
        waist,
    )
    clip = Image.new("L", size, 255)
    ImageDraw.Draw(clip).rectangle((0, bottom, w - 1, h - 1), fill=0)
    alpha = ImageChops.multiply(alpha, clip)
    with Image.open(src) as image:
        rgba = image.convert("RGBA")
    rgba.putalpha(ImageChops.multiply(rgba.getchannel("A"), alpha))
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(dest)
    return dest


def glow_png(
    dest: Path,
    size: tuple[int, int],
    center: tuple[float, float],
    sigma: float,
    rgb: tuple[float, float, float],
) -> Path:
    """Derive a cached radial glow texture in rig-percent units."""
    import math

    from PIL import Image

    w, h = size
    cx = center[0] / 100.0 * w
    cy = center[1] / 100.0 * h
    sx = sigma / 100.0 * w
    sy = sigma / 100.0 * h
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    pixels = image.load()
    color = tuple(round(max(0.0, min(1.0, c)) * 255) for c in rgb)
    for y in range(h):
        dy = (y - cy) / sy
        for x in range(w):
            dx = (x - cx) / sx
            d2 = dx * dx + dy * dy
            if d2 > 16.0:
                continue
            alpha = round(255 * math.exp(-d2 * 0.5))
            pixels[x, y] = (*color, alpha)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    image.save(dest)
    return dest


def _rig_json(art_dir: Path, manifest: RigManifest) -> dict:
    variant = manifest.variants["r045"]
    path = Path(art_dir) / Path(variant.rig_json).name
    return json.loads(path.read_text(encoding="utf-8"))


def _pivot_world(
    pct: tuple[float, float],
    height_m: float,
    size: tuple[int, int],
    feet: tuple[float, float],
):
    """Rig-percent point -> card-frame local (x, z) meters, feet-origin."""
    x, z = card_world_point(pct, feet, height_m, size)
    return (x, 0.0, z)


def build(actor, art_dir: Path, manifest: RigManifest):
    """Build the layered R045 cut-out on a card-plane Armature."""
    if not HAS_BPY:
        return None
    from .cards import build_card

    art_dir = Path(art_dir)
    rig = _rig_json(art_dir, manifest)
    width_px = int(next(f.width for f in manifest.files if f.path.endswith(".png")) or 0)
    height_px = int(next(f.height for f in manifest.files if f.path.endswith(".png")) or 0)
    if width_px <= 0 or height_px <= 0:
        return None
    height_m = manifest.height_m
    layout = layout_for_rig(rig, (width_px, height_px))
    png = art_dir / Path(manifest.variants["r045"].png).name
    feet = layout.points["feet"]

    root = bpy.data.objects.new(f"{actor}_root", None)
    bpy.context.collection.objects.link(root)
    root["slate_rig"] = "skull_mk3"

    # Card depth is the Y axis: the camera sits at -Y. The scroll is behind
    # the skull (positive Y), the jaw in front (negative Y), emission quads
    # closest to camera. Z is vertical in the card plane; never offset Z.
    skull_png = skull_masked_png(
        png, rig, art_dir / "R045_skull_mask.png", (width_px, height_px)
    )
    skull = build_card(
        f"{actor}_skull", skull_png, height_m, origin_pct=feet, location=(0, 0, 0)
    )
    skull.parent = root
    jaw_png = jaw_masked_png(
        png, rig, art_dir / "R045_jaw.png", (width_px, height_px)
    )
    jaw_hinge_xyz = _pivot_world(
        layout.jaw_card.pivot_pct, height_m, (width_px, height_px), feet
    )
    jaw = build_card(
        f"{actor}_jaw",
        jaw_png,
        height_m,
        origin_pct=layout.jaw_card.pivot_pct,
        uv_crop=layout.jaw_card.uv_crop,
        location=(jaw_hinge_xyz[0], -0.002, jaw_hinge_xyz[2]),
    )
    jaw.parent = root
    scroll = build_card(
        f"{actor}_scroll",
        png,
        height_m,
        origin_pct=layout.scroll_card.pivot_pct,
        uv_crop=layout.scroll_card.uv_crop,
        location=(0, 0.004, 0),  # behind the skull in card depth
    )
    scroll.parent = root
    for card in (skull, jaw, scroll):
        card.matrix_parent_inverse = root.matrix_world.inverted()

    # Armature in the card plane: jaw bone pivots at jaw_hinge, in the same
    # feet-relative frame as the cards. The bone is keyed for glTF export;
    # the jaw card itself carries the visible in-plane rotation (world Y).
    arm_data = bpy.data.armatures.new(f"{actor}_armature")
    arm = bpy.data.objects.new(f"{actor}_armature", arm_data)
    bpy.context.collection.objects.link(arm)
    arm.parent = root
    arm.matrix_parent_inverse = root.matrix_world.inverted()
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    hinge = _pivot_world(
        layout.jaw_card.pivot_pct, height_m, (width_px, height_px), feet
    )
    tip = _pivot_world(
        layout.points["jaw"], height_m, (width_px, height_px), feet
    )
    bone = arm_data.edit_bones.new("jaw")
    bone.head = hinge
    has_length = (tip[0] - hinge[0]) ** 2 + (tip[2] - hinge[2]) ** 2 > 1e-12
    bone.tail = tip if has_length else (hinge[0], hinge[1], hinge[2] + 0.12)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Emission quads from the manifest polygons, one per emitter.
    emitter_spec = next((e for e in rig["emitters"] if e["name"] == "optic"), {})
    rgb = tuple(emitter_spec.get("rgb", (1.0, 0.42, 0.14)))
    sigma = float(emitter_spec.get("sigma", 4.5))
    for quad in emission_quads(layout, manifest):
        x0 = min(x for x, _ in quad.polygon)
        x1 = max(x for x, _ in quad.polygon)
        y0 = min(y for _, y in quad.polygon)
        y1 = max(y for _, y in quad.polygon)
        center = ((x0 + x1) / 2, (y0 + y1) / 2)
        glow = glow_png(
            art_dir / f"R045_{quad.name}_glow.png",
            (width_px, height_px),
            center,
            sigma,
            rgb,
        )
        emissive = build_card(
            f"{actor}_{quad.name}",
            glow,
            height_m,
            origin_pct=feet,
            uv_crop=(x0, y0, x1, y1),
            location=(0, -0.004, 0),
        )
        emissive.parent = root
        emissive["emission_channel"] = quad.channel
        emissive.hide_render = True  # visible only when optic drives strength
        for node in emissive.data.materials[0].node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                node.inputs["Emission Color"].default_value = (1.0, 0.42, 0.14, 1.0)
                node.inputs["Emission Strength"].default_value = 0.0
        emissive["emission_strength_path"] = "Emission Strength"

    root["nine_rig"] = {
        "gain": layout.gain,
        "height_m": height_m,
        "width_px": width_px,
        "height_px": height_px,
    }
    root["nine_parts"] = {
        "skull": skull.name,
        "jaw": jaw.name,
        "scroll": scroll.name,
        "armature": arm.name,
    }
    return root


def bake(root_obj, plan: dict[str, list[tuple[int, float]]], start_frame: int) -> None:
    """Insert baked per-frame keys for every channel (no drivers)."""
    if not HAS_BPY or root_obj is None:
        return
    meta = root_obj.get("nine_rig", {})
    gain = float(meta.get("gain", GAIN_DEFAULT))
    parts = root_obj.get("nine_parts", {})
    arm = bpy.data.objects.get(parts.get("armature", ""))
    jaw = bpy.data.objects.get(parts.get("jaw", ""))
    scroll = bpy.data.objects.get(parts.get("scroll", ""))
    # plan keys are absolute video frames; bake() receives them directly from
    # ops_perform.build_bake_plan. Do NOT add start_frame again here: render
    # frame 1 samples video frame start_frame (SS-PERF frame mapping).
    frames = sorted({f for keys in plan.values() for f, _ in keys})
    for video_frame in frames:
        render_frame = video_frame - start_frame + 1
        pose = pose_for_frame(plan, start_frame, render_frame, gain=gain)
        # The cards lie in the XZ plane; world Y is the in-plane rotation
        # axis. Rotating about Z would yaw them edge-on (foreshortening).
        root_obj.location.z = pose.hover
        root_obj.rotation_euler.y = pose.tilt_deg * 3.141592653589793 / 180.0
        root_obj.scale = scale_from_push(pose.push)
        for path in ("location", "rotation_euler", "scale"):
            root_obj.keyframe_insert(data_path=path, frame=render_frame)
        if arm is not None:
            bone = arm.pose.bones.get("jaw")
            if bone is not None:
                bone.rotation_mode = "XYZ"
                # Local X points mostly world -Y; negate so the bone mirrors
                # the card's positive world-Y opening. Keying local Z (the
                # old choice) swung the bone out of the card plane entirely.
                bone.rotation_euler.x = -pose.jaw_angle_deg * 3.141592653589793 / 180.0
                bone.keyframe_insert(data_path="rotation_euler", frame=render_frame)
        if jaw is not None:
            # The jaw card carries the same visible in-plane rotation about
            # its hinge pivot; the bone action above is the glTF skeleton.
            jaw.rotation_euler.y = pose.jaw_angle_deg * 3.141592653589793 / 180.0
            jaw.keyframe_insert(data_path="rotation_euler", frame=render_frame)
            jaw["perf_jaw"] = pose.jaw
            jaw.keyframe_insert(data_path='["perf_jaw"]', frame=render_frame)
        if scroll is not None:
            scroll.rotation_euler.y = pose.scroll_deg * 3.141592653589793 / 180.0
            scroll.keyframe_insert(data_path="rotation_euler", frame=render_frame)
        strength = emission_strength(pose.optic)
        for obj in bpy.data.objects.values():
            if (
                getattr(obj, "parent", None) == root_obj
                and getattr(obj, "get", lambda _k: None)("emission_channel") is not None
            ):
                obj.hide_render = strength <= 0.01
                obj.keyframe_insert(data_path="hide_render", frame=render_frame)
                for node in obj.data.materials[0].node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        node.inputs["Emission Strength"].default_value = strength
                        obj.data.materials[0].node_tree.keyframe_insert(
                            data_path=EMISSION_KEY_PATH, frame=render_frame,
                        )

    anim = root_obj.animation_data
    if anim is not None and anim.action is not None:
        anim.action.name = "BAKE_nine"
