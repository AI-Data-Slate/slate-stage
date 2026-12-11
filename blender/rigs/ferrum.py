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

import json
import math
from pathlib import Path

from slate_stage.perform.channels import CHANNEL_SPECS, clamp
from slate_stage.rigs.ferrum_layout import channel_plan, plan_layout
from slate_stage.rigs.manifest import RigManifest

from .cards import HAS_BPY, build_card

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

# Bone-name -> which channel drives its vertical location (world units).
_BONE_LIFT = {"staff": "staff_lift"}

# Emission socket name prefix used for all custom-property keys.
_PROP_PREFIX = "ferrum_"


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


def build(actor, art_dir: Path, manifest: RigManifest, variant: str | None = None):
    """Build the Ferrum rig root object (or None when bpy is unavailable)."""
    if not HAS_BPY:
        return None
    import bpy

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

    # One armature in the card plane (XZ), with one bone per moving card.
    arm_data = bpy.data.armatures.new(f"{actor}_armature")
    arm = bpy.data.objects.new(f"{actor}_armature", arm_data)
    bpy.context.collection.objects.link(arm)
    arm.parent = root
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for bone_spec in layout.bones:
        bone = arm_data.edit_bones.new(bone_spec.name)
        x, z = _world_xy(bone_spec.pivot, height_m, aspect)
        bone.head = (x, 0.0, z)
        bone.tail = (x, 0.0, z + height_m * 0.04)
        if bone_spec.parent:
            bone.parent = arm_data.edit_bones[bone_spec.parent]
    bpy.ops.object.mode_set(mode="OBJECT")

    root["ferrum_armature"] = arm.name

    png = Path(art_dir) / Path(manifest.variants[chosen].png).name
    for card in layout.cards:
        pivot = layout.pivots[card.pivot_name]
        obj = build_card(
            f"{actor}_{card.name}",
            png,
            height_m,
            origin_pct=pivot,
            uv_crop=card.crop,
        )
        if obj is None:
            continue
        obj.parent = arm
        obj.parent_type = "BONE"
        obj.parent_bone = card.pivot_name
        obj["slate_card"] = card.name
        obj["slate_channel"] = card.channel or ""
        obj["ferrum_z"] = card.z_order
        # Emission overlays start at the documented rest strength. The material
        # is keyed directly in bake() (no drivers), so the mask animates.
        if card.channel in ("grille", "monocle_iris", "monocle_lid"):
            obj[f"{_PROP_PREFIX}{card.channel}"] = CHANNEL_SPECS["ferrum"][card.channel]["rest"]
            obj["ferrum_emission_channel"] = card.channel
    # Collect overlay materials so bake() can key emission without drivers.
    root["ferrum_overlay_names"] = [
        obj.name for obj in bpy.data.objects if obj.get("ferrum_emission_channel")
    ]
    return root


def _set_rotation(root, bone_name: str, degrees: float, frame: int) -> None:
    """Key a bone's Z rotation (radians) for a clamped channel value."""
    arm = getattr(root, "bones", None)
    bone = arm.get(bone_name) if isinstance(arm, dict) else None
    if bone is not None:
        bone.rotation_euler = (0.0, 0.0, math.radians(degrees))
        bone.keyframe_insert(data_path="rotation_euler", frame=frame)
        return
    # Blender object path (production): find the armature's pose bone.
    import bpy

    arm_name = root.get("ferrum_armature")
    armature = bpy.data.objects.get(arm_name) if arm_name else None
    if armature is None or bone_name not in armature.pose.bones:
        return
    pose_bone = armature.pose.bones[bone_name]
    pose_bone.rotation_mode = "XYZ"
    pose_bone.rotation_euler = (0.0, 0.0, math.radians(degrees))
    pose_bone.keyframe_insert(data_path="rotation_euler", frame=frame)


def _set_lift(root, bone_name: str, amount: float, frame: int) -> None:
    """Key a bone's vertical offset for a clamped lift channel."""
    arm = getattr(root, "bones", None)
    bone = arm.get(bone_name) if isinstance(arm, dict) else None
    if bone is not None:
        bone.location = (0.0, 0.0, amount)
        bone.keyframe_insert(data_path="location", frame=frame)
        return
    import bpy

    arm_name = root.get("ferrum_armature")
    armature = bpy.data.objects.get(arm_name) if arm_name else None
    if armature is None or bone_name not in armature.pose.bones:
        return
    pose_bone = armature.pose.bones[bone_name]
    pose_bone.location = (0.0, 0.0, amount)
    pose_bone.keyframe_insert(data_path="location", frame=frame)


def _key_emission(root, channel: str, keyed_frames: list[tuple[int, float]]) -> None:
    """Key the Principled emission strength on each overlay material.

    Grille's 0..1 fill drives its mask bottom-up via the card's UV crop and the
    emission socket; iris/lid drive their overlays' strength and visibility.
    No drivers or expressions: these are plain material keyframes.
    """
    try:
        names = root.get("ferrum_overlay_names", [])
    except AttributeError:
        return
    if not names:
        return
    try:
        import bpy
    except ImportError:
        return
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.get("ferrum_emission_channel") != channel:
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
            for frame, value in keyed_frames:
                socket.default_value = value
                socket.keyframe_insert(data_path="default_value", frame=frame)
        # Lid closes fully at 1.0: hide the iris overlay then.
        if channel == "monocle_lid":
            for frame, value in keyed_frames:
                obj.hide_render = value >= 0.95
                obj.keyframe_insert(data_path="hide_render", frame=frame)


def bake(
    root,
    plan: dict[str, list[tuple[int, float]]],
    start_frame: int,
    variant: str | None = None,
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

    # Each channel is a step curve: sample-and-hold from its documented rest.
    channels = CHANNELS
    for channel in channels:
        keys = plan.get(channel, [])
        if not keys:
            continue
        rest = CHANNEL_SPECS["ferrum"][channel]["rest"]
        current = float(rest)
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
            for frame, value in keyed_frames:
                _set_lift(root, bone_name, value * 0.02, frame)

        # Emission overlays and head lift are keyed as custom properties on the
        # root; the Blender cards read them via the material socket in build().
        root[f"{_PROP_PREFIX}{channel}"] = current
        for frame, _value in keyed_frames:
            root.keyframe_insert(
                data_path=f'["{_PROP_PREFIX}{channel}"]', frame=frame
            )
        if channel in ("grille", "monocle_iris", "monocle_lid"):
            _key_emission(root, channel, keyed_frames)
