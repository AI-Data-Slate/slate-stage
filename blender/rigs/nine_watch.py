"""Nine's left-facing listening view (``watch`` variant): head, two free pincers, hanging paper.

Pure placement lives in ``slate_stage.rigs.nine_watch_layout``. This module only builds the
cards and keys them. The jaw never moves in this view (it is for listening; a speaking Nine uses
the live R045 dialogue angle). The parchment hangs from a cranial socket hidden behind the skull
and is driven only by the skull transform; it is the rearmost layer and clear of both claws.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pragma: no cover - pytest without Blender
    bpy = None  # type: ignore[assignment]
    HAS_BPY = False

from slate_stage.rigs import nine_watch_layout as wl
from slate_stage.rigs.manifest import RigManifest

from .nine import (
    FLUSH_KEY,
    GAIN_DEFAULT,
    NINE_FLOAT_CLEARANCE_M,
    _hover_fit,
    _rig_json,
    jaw_drive_from_env,
    pose_for_frame,
    scale_from_push,
)

_RAD = math.pi / 180.0


def _sizes(art_dir: Path) -> dict[str, tuple[int, int]]:
    from PIL import Image

    out = {}
    for name in ("head", "far_claw", "near_claw", "paper"):
        with Image.open(art_dir / f"{name}.png") as img:
            out[name] = img.size
    return out


def build(actor, art_dir: Path, manifest: RigManifest):
    if not HAS_BPY:
        return None
    from .cards import build_card

    art_dir = Path(art_dir)
    meta = json.loads((art_dir / "angles.json").read_text(encoding="utf-8"))
    cards = wl.layout(meta, _sizes(art_dir))
    rig = _rig_json(art_dir, manifest)
    r045 = manifest.variants["r045"]
    feet = r045.origin_pct

    root = bpy.data.objects.new(f"{actor}_root", None)
    bpy.context.collection.objects.link(root)
    root[("slate_rig")] = "skull_mk3"

    parts: dict[str, str] = {}
    for name in wl.DRAW_ORDER:
        c = cards[name]
        height_m = c.size_px[1] * wl.MPP  # every layer shares one paint frame
        obj = build_card(
            f"{actor}_{name}",
            art_dir / c.png,
            height_m,
            origin_pct=c.pivot_pct,
            location=(c.local_xz[0], c.depth_m, c.local_xz[1]),
        )
        obj.rotation_euler.y = c.roll_deg * _RAD
        obj.parent = root
        obj.matrix_parent_inverse = root.matrix_world.inverted()
        parts[name] = obj.name

    root["slate_rest_lift_m"] = (
        100.0 - float(feet[1])
    ) / 100.0 * manifest.height_m + NINE_FLOAT_CLEARANCE_M
    root["nine_rig"] = {
        "gain": GAIN_DEFAULT,
        "height_m": manifest.height_m,
        "hover_fit": _hover_fit(rig),
    }
    root["nine_variant"] = "watch"
    root["nine_parts"] = parts
    return root


def bake(root_obj, plan, start_frame: int) -> None:
    """Key the skull transform; claws trail it, paper hangs plumb from the cranial socket."""
    if not HAS_BPY or root_obj is None:
        return
    meta = root_obj.get("nine_rig", {})
    gain = float(meta.get("gain", GAIN_DEFAULT))
    parts = root_obj.get("nine_parts", {})
    objs = {k: bpy.data.objects.get(v) for k, v in parts.items()}
    frames = sorted(
        {f for ch, keys in plan.items() if ch != FLUSH_KEY for f, _ in keys if f >= start_frame}
    )
    base_z = float(root_obj.get("nine_base_z", root_obj.location.z))
    root_obj["nine_base_z"] = base_z
    base_scale = tuple(float(v) for v in root_obj.get("nine_base_scale", root_obj.scale))
    root_obj["nine_base_scale"] = base_scale
    sx, sy, sz = base_scale
    placed_h = float(meta.get("height_m", 1.0)) * sz / float(meta.get("hover_fit", 1.0))
    per_unit = 2.0 * placed_h / 28.0
    drive = jaw_drive_from_env()
    for video_frame in frames:
        rf = video_frame - start_frame + 1
        pose = pose_for_frame(plan, start_frame, rf, gain=gain, jaw_drive=drive)
        wl.check_not_speaking(pose.jaw)
        root_obj.location.z = base_z + pose.hover * per_unit
        root_obj.rotation_euler.y = pose.tilt_deg * _RAD
        px, py, pz = scale_from_push(pose.push)
        root_obj.scale = (sx * px, sy * py, sz * pz)
        for path in ("location", "rotation_euler", "scale"):
            root_obj.keyframe_insert(data_path=path, frame=rf)
        for name, lag in wl.CLAW_LAG.items():
            claw = objs.get(name)
            if claw is None:
                continue
            prev = pose_for_frame(plan, start_frame, max(1, rf - lag), gain=gain, jaw_drive=drive)
            settle = wl.claw_settle(name, pose.tilt_deg, prev.tilt_deg)
            claw.rotation_euler.y = (wl.VIEW_DEGREES + settle) * _RAD
            claw.keyframe_insert(data_path="rotation_euler", frame=rf)
        paper = objs.get("paper")
        if paper is not None:
            # Plumb under gravity: cancel the skull roll, then the small skull-driven lag.
            paper.rotation_euler.y = wl.sheet_roll_deg(pose.tilt_deg, pose.hover) * _RAD
            paper.keyframe_insert(data_path="rotation_euler", frame=rf)
    anim = root_obj.animation_data
    if anim is not None and anim.action is not None:
        anim.action.name = "BAKE_nine_watch"
