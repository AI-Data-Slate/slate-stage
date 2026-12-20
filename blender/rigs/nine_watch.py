"""Nine's left-facing listening view (``watch`` variant): head, two free pincers, hanging paper.

Pure placement lives in ``slate_stage.rigs.nine_watch_layout``. This module only builds the
cards and keys them. The jaw never moves in this view (it is for listening; a speaking Nine uses
the live R045 dialogue angle). The parchment hangs from a cranial socket hidden behind the skull
and is driven only by the skull transform; it is the rearmost layer and clear of both claws.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pragma: no cover - pytest without Blender
    bpy = None  # type: ignore[assignment]
    HAS_BPY = False

from slate_stage.rigs import nine_scroll as ns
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
    for name in wl.ALL_LAYERS:
        with Image.open(art_dir / f"{name}.png") as img:
            out[name] = img.size
    return out


def _make_cloth(obj, card) -> None:
    """Swap the paper card's quad for the 9 x 33 scroll-v7 surface (same material and texture).

    Vertices are root-local metres (anchor at 0,0; z up). The rest shape is the sheet hanging
    plumb from the cranial socket; ``_bake_cloth`` adds one shape key per frame.
    """
    rows, cols = ns.ROWS, ns.COLS
    v_tex = ns.texture_rows()
    # Rest shape: the sheet settled (pre-rolled) on a level, still skull - a real hanging sheet
    # even when no bake runs (a keyless hold).
    level = ns.carrier([0.0], [0.0])
    rest = ns.local_surface(ns.solve(level)[0], level[0][:3], 0.0, 0.0, ns.socket_px(0.0, 0.0))
    verts = [(x * wl.MPP, 0.0, -y * wl.MPP) for x, y in rest]
    uvs = []
    for r in range(rows):
        for c in range(cols):
            uvs.append((c / (cols - 1), 1.0 - v_tex[r]))
    faces = [
        (r * cols + c, r * cols + c + 1, (r + 1) * cols + c + 1, (r + 1) * cols + c)
        for r in range(rows - 1)
        for c in range(cols - 1)
    ]
    mesh = bpy.data.meshes.new(f"{obj.name}_cloth")
    mesh.from_pydata(verts, [], faces)
    mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        mesh.uv_layers.active.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.update()
    for material in obj.data.materials:
        mesh.materials.append(material)
    old = obj.data
    obj.data = mesh
    bpy.data.meshes.remove(old)
    obj.location = (0.0, card.depth_m, 0.0)
    obj.rotation_euler.y = 0.0
    obj["slate_cloth"] = True


def _bake_cloth(obj, track, fps: float, start_frame: int) -> None:
    """One shape key per frame of the solved sheet; each key is 1 on its own frame only."""
    mesh = obj.data
    # The basis is the first solved frame: any frame outside the window (and any exporter that
    # does not evaluate the shape keys) still sees a real, hanging sheet, never a flat strip.
    for vertex, co in zip(mesh.vertices, track[0][1], strict=True):
        vertex.co = co
    mesh.update()
    mesh.shape_key_add(name="Basis", from_mix=False)
    n = len(mesh.vertices)
    for rf, pts in track:
        key = mesh.shape_key_add(name=f"f{rf}", from_mix=False)
        key.relative_key = mesh.shape_keys.key_blocks["Basis"]
        for i in range(n):
            key.data[i].co = pts[i]
        for frame, value in ((rf - 1, 0.0), (rf, 1.0), (rf + 1, 0.0)):
            key.value = value
            key.keyframe_insert(data_path="value", frame=frame)
    obj["slate_cloth_fps"] = fps


def build(actor, art_dir: Path, manifest: RigManifest):
    if not HAS_BPY:
        return None
    from .cards import build_card

    art_dir = Path(art_dir)
    angles_bytes = (art_dir / "angles.json").read_bytes()
    meta = json.loads(angles_bytes.decode("utf-8"))
    # Fail closed before any card exists: the staged v7 binding (paper + backing matte bytes) and
    # the scene station that names exactly this angles.json. No v6 art can be built here.
    wl.check_binding(meta, art_dir)
    station = json.loads((art_dir / "station.json").read_text(encoding="utf-8"))
    wl.check_station(station, hashlib.sha256(angles_bytes).hexdigest())
    cards = wl.layout(meta, _sizes(art_dir))
    # The v7 backing matte is a mask, not a card: prove it exactly cleans the old painted receipt
    # (the cloth is then the only sheet) before anything is built; the clearance gate runs it too.
    from PIL import Image

    from slate_stage.rigs import nine_watch_clearance as clr

    with Image.open(art_dir / "R045.png") as painted, Image.open(art_dir / "body.png") as body:
        matte = clr.matte_coverage(painted, body)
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
        if name == "paper":
            _make_cloth(obj, c)

    root["slate_rest_lift_m"] = (
        100.0 - float(feet[1])
    ) / 100.0 * manifest.height_m + NINE_FLOAT_CLEARANCE_M
    root["nine_rig"] = {
        "gain": GAIN_DEFAULT,
        "height_m": manifest.height_m,
        "hover_fit": _hover_fit(rig),
    }
    root["nine_variant"] = "watch"
    root["nine_matte"] = matte.as_dict()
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
        # The 9 x 33 scroll-v7 cloth hangs from the cranial socket, driven by the skull channels
        # alone (tilt + hover, never speech); it is solved over the whole contiguous window (a
        # keyless hold still gets its one hanging frame).
        window = (
            range(min(frames), max(frames) + 1) if frames else range(start_frame, start_frame + 1)
        )
        poses = []
        for video_frame in window:
            pose = pose_for_frame(
                plan, start_frame, video_frame - start_frame + 1, gain=gain, jaw_drive=drive
            )
            wl.check_not_speaking(pose.jaw)
            poses.append(pose)
        tilts = [p.tilt_deg for p in poses]
        lifts = [p.hover * per_unit / sz / wl.MPP for p in poses]  # root-local paint px
        fps = float(bpy.context.scene.render.fps or ns.FPS)
        track_drive = ns.carrier(tilts, lifts)
        surface = ns.solve(track_drive, fps=fps)
        pin0 = ns.socket_px(tilts[0], lifts[0])
        keys = []
        for i, video_frame in enumerate(window):
            local = ns.local_surface(surface[i], track_drive[i][:3], tilts[i], lifts[i], pin0)
            keys.append(
                (
                    video_frame - start_frame + 1,
                    [(x * wl.MPP, 0.0, -y * wl.MPP) for x, y in local],
                )
            )
        _bake_cloth(paper, keys, fps, start_frame)
    anim = root_obj.animation_data
    if anim is not None and anim.action is not None:
        anim.action.name = "BAKE_nine_watch"
