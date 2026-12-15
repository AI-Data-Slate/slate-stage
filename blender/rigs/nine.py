"""Nine Mk III R045 2.5D rig (bpy glue; pure pose math is pytest-testable).

Layer plan (``slate_stage.rigs.nine_layout``) reads the approved warp rig:
skull card, jaw region card clipped at both hand-read lines and the waist so
the baked scroll never moves with the jaw, a scroll card for secondary sway,
and emission quads for the optic and cranium candle. An Armature in the card
plane skins the jaw card to a bone pivoting at ``jaw_hinge``; the bone is
rolled so local X is world depth, giving exact in-plane opening. The rest
pose is pixel-faithful to R045.png.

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
import contextlib
import json
import math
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

# Scroll tip height above the placed floor at rest. Must exceed the hover clamp
# (0.5 m, channels.py) so the lowest valid bob (hover_min) still clears the floor.
NINE_FLOAT_CLEARANCE_M = 0.6
CHANNELS = ("jaw", "optic", "hover", "tilt", "push")
GAIN_DEFAULT = 8.0
JAW_DRIVE_MAX = 4.0  # render-time jaw multiplier ceiling (slice uses 1.5; rig default 1.0)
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


PUSH_EASE_FRAMES = 8
# channel -> (ease frames, jump size that counts as a sudden step)
EASED_JUMPS = {"hover": (6, 0.15), "tilt": (4, 1.0), "push": (PUSH_EASE_FRAMES, 0.01)}
# Pre-window frames needed to reproduce eased poses at a window boundary.
BAKE_HISTORY_FRAMES = max(e for e, _ in EASED_JUMPS.values())
# Reserved plan entry: ``[(video_frame, 0.0), ...]`` frames where easing history
# is flushed (hard cuts / flush_rig_history). Not a channel; never keyed.
FLUSH_KEY = "_flush"


def _eased_value(
    keys: list[tuple[int, float]],
    video_frame: int,
    rest: float,
    ease: int,
    jump: float,
    flush_at: int | None = None,
) -> float:
    """Held value with sudden steps (> `jump`) ramped over `ease` frames.

    The bake plan is dense (one key per frame), so a step shows up as one big
    frame-to-frame change. Each step in the last `ease` frames is replaced by a
    smoothstep from the previous value; small continuous motion is untouched
    and a window that opens inside a held value gets no phantom ramp-in.
    """
    value = _held_value(keys, video_frame, rest)
    if not keys:
        return value
    first = keys[0][0]
    lo = max(video_frame - ease + 1, first + 1)
    if flush_at is not None:
        # A flush frame is the first frame of a new shot: steps at or before it
        # belong to the previous shot and must not re-ease into this one.
        lo = max(lo, flush_at + 1)
    for j in range(lo, video_frame + 1):
        delta = _held_value(keys, j, rest) - _held_value(keys, j - 1, rest)
        if abs(delta) > jump:
            u = (video_frame - j + 1) / ease
            value -= delta * (1.0 - u * u * (3.0 - 2.0 * u))
    return value


def jaw_drive_from_env() -> float:
    """Opt-in render-time jaw openness multiplier (SLATE_NINE_JAW_DRIVE); 1.0 = rig default.

    The aired rig drives ``mouth`` from the voice envelope (``min(1, voice*1.15)``),
    which sits near full on loud syllables; viseme levels (C=0.5, E=0.6) do not.
    Applied to the rendered angle only; the cue channel (sync) is unchanged.
    """
    import os

    try:
        value = float(os.environ.get("SLATE_NINE_JAW_DRIVE", "1"))
    except ValueError:
        return 1.0
    return value if math.isfinite(value) and 0 < value <= JAW_DRIVE_MAX else 1.0


def pose_for_frame(
    plan: dict[str, list[tuple[int, float]]],
    start_frame: int,
    frame: int,
    gain: float = GAIN_DEFAULT,
    jaw_drive: float = 1.0,
) -> Pose:
    """Sample the baked channel plan at a render frame (1 = start_frame)."""
    if not math.isfinite(jaw_drive) or not 0 < jaw_drive <= JAW_DRIVE_MAX:
        raise ValueError(
            f"jaw_drive must be finite and in (0, {JAW_DRIVE_MAX:g}]; got {jaw_drive!r}"
        )
    video_frame = start_frame + frame - 1
    jaw = clamp_channel("jaw", _held_value(plan.get("jaw", []), video_frame, 0.0))
    optic = clamp_channel("optic", _held_value(plan.get("optic", []), video_frame, 0.0))
    flush_at = max(
        (f for f, _ in plan.get(FLUSH_KEY, []) if f <= video_frame), default=None
    )

    def eased(name: str, rest: float) -> float:
        ease, jump = EASED_JUMPS[name]
        return _eased_value(plan.get(name, []), video_frame, rest, ease, jump, flush_at)

    hover = clamp_channel("hover", eased("hover", 0.0))
    tilt = clamp_channel("tilt", eased("tilt", 0.0))
    push = push_scale(eased("push", 1.0))
    return Pose(
        jaw=jaw,
        optic=optic,
        hover=hover,
        tilt_deg=tilt,
        push=push,
        jaw_angle_deg=jaw_angle_deg(min(1.0, jaw * jaw_drive), gain),
        scroll_deg=scroll_sway_deg(tilt, hover),
    )


def scale_from_push(value: float) -> tuple[float, float, float]:
    """Uniform, always-positive scale from a push channel value."""
    s = push_scale(value)
    return (s, s, s)


def emission_strength(optic: float) -> float:
    """Map 0..1 optic to the warp rig eye_glow range (0..2)."""
    return clamp_channel("optic", optic) * EYE_GLOW_MAX


def _jaw_alpha_mask(
    size: tuple[int, int], rig: dict, *, inside: bool
):
    """Build the jaw-region alpha mask with clip lines and no feather loss.

    The ellipse boundary and hand-read clip lines are a binary split; the
    static skull gets the *exact pixelwise complement*, so the pair always
    reconstructs the original PNG alpha with no feather-loss band.
    """
    import math

    from PIL import Image, ImageChops, ImageDraw

    w, h = size
    region = rig["regions"]["jaw"]
    cx, cy = region["c"]
    rx, ry = (float(v) for v in region["r"])
    steps = 1  # binary split: no complementary feather to lose at rest
    feather = 0.0
    layering = Image.new("L", size, 0 if inside else 255)
    draw = ImageDraw.Draw(layering)
    for i in range(steps + 1):
        grow = 1.0 + (steps - i) / steps * feather
        box = (
            round((cx - rx * grow) / 100 * w),
            round((cy - ry * grow) / 100 * h),
            round((cx + rx * grow) / 100 * w),
            round((cy + ry * grow) / 100 * h),
        )
        alpha = round(255 * i / steps) if inside else round(255 * (steps - i) / steps)
        draw.ellipse(box, fill=alpha)

    # The source warp rig clips the jaw weight to the hand-read lines so the
    # baked scroll behind the skull stays still. Keep only the included side.
    included = Image.new("L", size, 255)
    pixels = included.load()
    lines = rig.get("lines", {})
    for name, side in rig["deformers"][0]["weight"].get("clip", []):
        (ax, ay), (bx, by) = lines[name]
        length = math.hypot(bx - ax, by - ay)
        if length == 0:
            continue
        for y in range(h):
            py = (y + 0.5) / h * 100
            for x in range(w):
                px = (x + 0.5) / w * 100
                dist = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / length
                # Binary clip keeps the jaw/skull pair exact at rest; the
                # source rig's 1.2% transition is a warp-weight nicety that
                # cannot be represented by two hard alpha cards.
                keep = 255 if side * dist >= 0 else 0
                if keep < pixels[x, y]:
                    pixels[x, y] = keep

    clip = ImageChops.multiply(layering, included)
    band_mask = Image.new("L", size, 255)
    waist = round(float(rig["levels"]["waist"]) / 100 * h)
    ImageDraw.Draw(band_mask).rectangle((0, waist, w - 1, h - 1), fill=0)
    return ImageChops.multiply(clip, band_mask)


def skull_masked_png(src: Path, rig: dict, dest: Path, size: tuple[int, int]) -> Path:
    """Derive the static skull PNG with jaw pixels removed exactly.

    The mask is the pixelwise complement of the jaw card's region alpha, so a
    feathered jaw boundary does not punch a hole in the rest pose. The whole
    waist..hem band is removed as well because the scroll card sways
    independently: leaving it here leaves a static ghost behind every sway.
    """
    from PIL import Image, ImageChops, ImageDraw

    src, dest = Path(src), Path(dest)
    alpha = ImageChops.invert(_jaw_alpha_mask(size, rig, inside=True))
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
    """Derive the jaw card PNG: only the clipped region stays opaque.

    ``build_card`` crops a rectangle; without this mask its corners carry
    skull pixels that rotate in front of the static skull at every jaw angle.
    """
    from PIL import Image, ImageChops

    src, dest = Path(src), Path(dest)
    alpha = _jaw_alpha_mask(size, rig, inside=True)
    with Image.open(src) as image:
        rgba = image.convert("RGBA")
    rgba.putalpha(ImageChops.multiply(rgba.getchannel("A"), alpha))
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(dest)
    return dest


def backing_png(src: Path, rig: dict, dest: Path, size: tuple[int, int]) -> Path:
    """Static plate behind skull/jaw/scroll: smooth fill where those cards move.

    The jaw opening and the scroll sway slide card pixels away from the
    static skull; without this plate the background shows through as a hard
    crescent/seam. Alpha is limited to the original silhouette, so the rest
    outline is unchanged and the plate is hidden behind the real cards.
    """
    from PIL import Image, ImageChops, ImageDraw

    from .cards import pyramid_fill

    src, dest = Path(src), Path(dest)
    w, h = size
    hole = _jaw_alpha_mask(size, rig, inside=True)
    waist = round(float(rig["levels"]["waist"]) / 100 * h)
    ImageDraw.Draw(hole).rectangle((0, waist, w - 1, h - 1), fill=255)
    with Image.open(src) as image:
        rgba = image.convert("RGBA")
    orig = rgba.getchannel("A")
    outside = rgba.copy()
    outside.putalpha(ImageChops.multiply(orig, ImageChops.invert(hole)))
    plate = pyramid_fill(outside)
    coverage = plate.getchannel("A").point(
        [0 if v < 128 else min(255, round((v - 128) * 3.5)) for v in range(256)]
    )
    plate.putalpha(ImageChops.multiply(orig, coverage))
    dest.parent.mkdir(parents=True, exist_ok=True)
    plate.save(dest)
    return dest


def scroll_masked_png(src: Path, rig: dict, dest: Path, size: tuple[int, int]) -> Path:
    """Derive the scroll card PNG from the waist..hem band of the source."""
    from PIL import Image, ImageChops, ImageDraw

    src, dest = Path(src), Path(dest)
    w, h = size
    waist = round(float(rig["levels"]["waist"]) / 100 * h)
    band = Image.new("L", size, 0)
    ImageDraw.Draw(band).rectangle((0, waist, w - 1, h - 1), fill=255)
    with Image.open(src) as image:
        rgba = image.convert("RGBA")
    rgba.putalpha(ImageChops.multiply(rgba.getchannel("A"), band))
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(dest)
    return dest


def glow_png(
    dest: Path,
    size: tuple[int, int],
    center: tuple[float, float],
    sigma: float,
    rgb: tuple[float, float, float],
    uv_crop: tuple[float, float, float, float] | None = None,
) -> Path:
    """Derive a cached radial glow texture in rig-percent units."""
    import math

    from PIL import Image

    w, h = size
    cx = center[0] / 100.0 * w
    cy = center[1] / 100.0 * h
    rx = (uv_crop[2] - uv_crop[0]) * 0.5 / 100.0 * w if uv_crop is not None else 0.0
    ry = (uv_crop[3] - uv_crop[1]) * 0.5 / 100.0 * h if uv_crop is not None else 0.0
    sx = min(sigma / 100.0 * w, rx / 2.2) if rx > 0.0 else sigma / 100.0 * w
    sy = min(sigma / 100.0 * h, ry / 2.2) if ry > 0.0 else sigma / 100.0 * h
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    pixels = image.load()
    assert pixels is not None
    color = tuple(round(max(0.0, min(1.0, c)) * 255) for c in rgb)
    for y in range(h):
        dy = (y - cy) / sy
        ey = (y - cy) / ry if ry > 0.0 else 0.0
        if ry > 0.0 and abs(ey) >= 1.0:
            continue
        for x in range(w):
            if rx > 0.0:
                ex = (x - cx) / rx
                r2 = ex * ex + ey * ey
                if r2 >= 1.0:
                    continue
                edge = 1.0 - r2
            else:
                edge = 1.0
            dx = (x - cx) / sx
            d2 = dx * dx + dy * dy
            if d2 > 16.0:
                continue
            alpha = round(255 * math.exp(-d2 * 0.5) * edge)
            if alpha > 0:
                pixels[x, y] = (*color, alpha)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    image.save(dest)
    return dest


def _rig_json(art_dir: Path, manifest: RigManifest) -> dict:
    variant = manifest.variants["r045"]
    path = Path(art_dir) / Path(variant.rig_json).name
    return json.loads(path.read_text(encoding="utf-8"))


def _hover_fit(rig: dict) -> float:
    """Full-card height / nominal design height (aired stage.py: 72.5 / bone span)."""
    try:
        b0, b1 = rig["bone"]
        span = float(b1) - float(b0)
    except (KeyError, TypeError, ValueError):
        return 1.0
    return 72.5 / span if span > 0 else 1.0


def _pivot_world(
    pct: tuple[float, float],
    height_m: float,
    size: tuple[int, int],
    feet: tuple[float, float],
):
    """Rig-percent point -> card-frame local (x, z) meters, feet-origin."""
    x, z = card_world_point(pct, feet, height_m, size)
    return (x, 0.0, z)


def build(actor, art_dir: Path, manifest: RigManifest, variant: str | None = None):
    """Build the layered R045 cut-out on a card-plane Armature.

    ``variant`` is accepted for the shared rig-registry contract (Ferrum uses
    it to pick staff/nostaff). Mk III has exactly one approved view, R045, so
    any variant name still builds that view; the manifest validator rejects
    unknown variants before the director runs.
    """
    if not HAS_BPY:
        return None
    from .cards import build_card

    art_dir = Path(art_dir)
    rig = _rig_json(art_dir, manifest)
    variant = manifest.variants["r045"]
    width_px = int(next(f.width for f in manifest.files if f.path == variant.png))
    height_px = int(next(f.height for f in manifest.files if f.path == variant.png))
    if width_px <= 0 or height_px <= 0:
        return None
    height_m = manifest.height_m
    layout = layout_for_rig(rig, (width_px, height_px))
    png = art_dir / Path(variant.png).name
    feet = layout.points["feet"]

    root = bpy.data.objects.new(f"{actor}_root", None)
    bpy.context.collection.objects.link(root)
    root["slate_rig"] = "skull_mk3"

    # Armature first: the visible jaw card is bone-parented to it below, so
    # the exported GLB has a mesh node bound to the animated jaw bone.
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
    # Roll the bone so its local X is world depth (camera at -Y) and local Z
    # is in the card plane. Then local-X rotation is exactly the in-plane
    # jaw opening; without the roll the bone drifts 16 mm out of plane at 8deg.
    from mathutils import Vector

    direction = Vector(bone.tail) - Vector(bone.head)
    in_plane = Vector((-direction.z, 0.0, direction.x))
    if in_plane.length > 1e-9:
        bone.align_roll(in_plane.normalized())
    bpy.ops.object.mode_set(mode="OBJECT")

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
    skull.matrix_parent_inverse = root.matrix_world.inverted()
    jaw_png = jaw_masked_png(
        png, rig, art_dir / "R045_jaw.png", (width_px, height_px)
    )
    teeth_png = None
    from slate_stage.rigs.jaw_cut import jaw_cut_enabled, jaw_cut_pngs

    if jaw_cut_enabled(rig):
        # Opt-in (SLATE_NINE_JAW_CUT=1): fixed upper teeth + dark mouth fill,
        # as in the warp rig's `cut`. Default build is unchanged.
        from PIL import Image

        with Image.open(png) as source:
            jaw_png, teeth_png = jaw_cut_pngs(
                source.convert("RGBA"), jaw_png, rig, art_dir
            )
    jaw_hinge_xyz = hinge
    if teeth_png is not None:
        teeth = build_card(
            f"{actor}_teeth",
            teeth_png,
            height_m,
            origin_pct=feet,
            location=(0, -0.003, 0),  # fixed, in front of the moving jaw card
        )
        teeth.parent = root
        teeth.matrix_parent_inverse = root.matrix_world.inverted()
    jaw = build_card(
        f"{actor}_jaw",
        jaw_png,
        height_m,
        origin_pct=layout.jaw_card.pivot_pct,
        uv_crop=layout.jaw_card.uv_crop,
        location=(jaw_hinge_xyz[0], -0.002, jaw_hinge_xyz[2]),
    )
    # glTF requires the armature to be the skinned mesh's parent. Keep the
    # authored rest placement by cancelling the armature's world transform.
    jaw.parent = arm
    jaw.matrix_parent_inverse = arm.matrix_world.inverted()
    # Real skin binding via an Armature modifier makes glTF emit a skin and
    # a mesh node that references it. All jaw vertices belong to the jaw bone
    # (a rigid cut-out region); keep the authored world placement at rest.
    group = jaw.vertex_groups.new(name="jaw")
    group.add(list(range(len(jaw.data.vertices))), 1.0, "REPLACE")
    modifier = jaw.modifiers.new(name="NineJawSkin", type="ARMATURE")
    modifier.object = arm
    scroll_png = scroll_masked_png(
        png, rig, art_dir / "R045_scroll.png", (width_px, height_px)
    )
    scroll = build_card(
        f"{actor}_scroll",
        scroll_png,
        height_m,
        origin_pct=layout.scroll_card.pivot_pct,
        uv_crop=layout.scroll_card.uv_crop,
        location=(0, 0.004, 0),  # behind the skull in card depth
    )
    scroll.parent = root
    scroll.matrix_parent_inverse = root.matrix_world.inverted()
    plate = build_card(
        f"{actor}_backing",
        backing_png(png, rig, art_dir / "R045_backing.png", (width_px, height_px)),
        height_m,
        origin_pct=feet,
        location=(0, 0.008, 0),  # behind the scroll in card depth
    )
    plate.parent = root
    plate.matrix_parent_inverse = root.matrix_world.inverted()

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
            uv_crop=(x0, y0, x1, y1),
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
        nt = emissive.data.materials[0].node_tree
        tex_node = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
        bsdf_node = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf_node is not None:
            bsdf_node.inputs["Emission Color"].default_value = (*rgb, 1.0)
            bsdf_node.inputs["Emission Strength"].default_value = 0.0
            if tex_node is not None:
                scale_node = nt.nodes.new("ShaderNodeVectorMath")
                scale_node.operation = "SCALE"
                nt.links.new(tex_node.outputs["Color"], scale_node.inputs[0])
                nt.links.new(tex_node.outputs["Alpha"], scale_node.inputs["Scale"])
                nt.links.new(scale_node.outputs["Vector"], bsdf_node.inputs["Emission Color"])
        emissive["emission_strength_path"] = "Emission Strength"

    # The skull's 'feet' anchor sits ~29% up the card (the scroll hangs below it),
    # so a root at floor level buried the scroll and the lower skull under the
    # ground plane. The registry lifts the placed root by this much so the scroll
    # tip floats NINE_FLOAT_CLEARANCE_M above the floor like Ferrum's boots.
    root["slate_rest_lift_m"] = (
        (100.0 - float(feet[1])) / 100.0 * height_m + NINE_FLOAT_CLEARANCE_M
    )
    root["nine_rig"] = {
        "gain": layout.gain,
        "height_m": height_m,
        # Card-height / nominal-design-height ratio (72.5 / bone span of the
        # rig json); hover amplitude is defined on the NOMINAL height only.
        "hover_fit": _hover_fit(rig),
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
    scroll = bpy.data.objects.get(parts.get("scroll", ""))
    # plan keys are absolute video frames; bake() receives them directly from
    # ops_perform.build_bake_plan. Do NOT add start_frame again here: render
    # frame 1 samples video frame start_frame (SS-PERF frame mapping).
    # Frames before start_frame are easing history only: sampled, never keyed.
    frames = sorted(
        {
            f
            for ch, keys in plan.items()
            if ch != FLUSH_KEY
            for f, _ in keys
            if f >= start_frame
        }
    )
    # hover is an offset from the placed height, not an absolute world Z:
    # overwriting location.z dropped Nine to the floor in staged scenes.
    base_z = root_obj.get("nine_base_z")
    if base_z is None:
        base_z = float(root_obj.location.z)
        # first bake wins; later bakes reuse it (test doubles lack item assignment)
        with contextlib.suppress(TypeError):
            root_obj["nine_base_z"] = base_z
    base_z = float(base_z)
    # Same pattern for scale: a staged cast mark sets root.scale once; the push
    # channel multiplies it instead of replacing it (and never compounds).
    base_scale = root_obj.get("nine_base_scale")
    if base_scale is None:
        base_scale = tuple(float(v) for v in root_obj.scale)
        with contextlib.suppress(TypeError):
            root_obj["nine_base_scale"] = base_scale
    sx, sy, sz = (float(v) for v in base_scale)
    # hover is normalized (+/-0.5 at the clamp), not metres: convert to a small
    # fraction of the placed NOMINAL height (reference stage.py: k.h/28 where
    # k.h is nominal; the card is nominal * hover_fit). The actor is not shrunk.
    placed_h = float(meta.get("height_m", 1.0)) * sz / float(meta.get("hover_fit", 1.0))
    hover_m_per_unit = 2.0 * placed_h / 28.0
    for video_frame in frames:
        render_frame = video_frame - start_frame + 1
        pose = pose_for_frame(
            plan, start_frame, render_frame, gain=gain, jaw_drive=jaw_drive_from_env()
        )
        # The cards lie in the XZ plane; world Y is the in-plane rotation
        # axis. Rotating about Z would yaw them edge-on (foreshortening).
        root_obj.location.z = base_z + pose.hover * hover_m_per_unit
        root_obj.rotation_euler.y = pose.tilt_deg * 3.141592653589793 / 180.0
        px, py, pz = scale_from_push(pose.push)
        root_obj.scale = (sx * px, sy * py, sz * pz)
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
        if scroll is not None:
            scroll.rotation_euler.y = pose.scroll_deg * 3.141592653589793 / 180.0
            scroll.keyframe_insert(data_path="rotation_euler", frame=render_frame)
        strength = emission_strength(pose.optic)
        for obj in bpy.data.objects.values():
            if (
                getattr(obj, "parent", None) == root_obj
                and getattr(obj, "get", lambda _k: None)("emission_channel") is not None
            ):
                # Material socket keys do not survive glTF export. An
                # exportable object-scale channel makes optic replayable in a
                # GLB consumer: at zero the quad collapses to a hairline, at
                # full strength it fills the hand-placed emitter rect.
                s = max(1e-4, clamp_channel("optic", pose.optic))
                obj.scale = (s, 1.0, s)
                obj.keyframe_insert(data_path="scale", frame=render_frame)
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
