"""Pose library Blender glue: baked pose Actions + beat-driven pose layer.

All bpy access stays inside the functions that need it, so pytest imports the
pure helpers (``pose_name_at``, ``layer_plan``) without Blender. The director
calls one function here (``director_bake_and_export``), keeping director.py
well under the 400-LOC ceiling.

Pose = a steady BASE offset; SS-PERF curves are additive on top and stay
byte-identical in performance.json. Speech channels (jaw/optic/grille/
head_lift) are NOT shifted by poses: the qa.sync lip-sync gate reads those
curves directly from performance.json. Final composite values are always
clamped with the same rig clamp table.

Every library pose is baked as a named Action on a hidden Empty node so
``scene.glb`` carries ``POSE_<rig>_<pose>`` animations for Godot consumers.
"""

from __future__ import annotations

from pathlib import Path

from slate_stage.perform.channels import CHANNEL_SPECS, clamp
from slate_stage.rigs.poses import REST, RIG_TO_ACTOR, library_for_rig
from slate_stage.transitions import (
    history_flush_frames,
    pose_mix_schedule,
    trim_history_at_cuts,
)

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pytest / non-Blender import
    bpy = None  # type: ignore[assignment]
    HAS_BPY = False

# Speech channels belong to the performance artifact, not to a mood pose.
SPEECH_CHANNELS = frozenset({"jaw", "optic", "grille", "head_lift"})


def pose_name_at(scene, actor_id: str, t_s: float, assets: Path | None = None) -> str:
    """Pose active for ``actor_id`` at scene time ``t_s`` (unknown -> rest)."""
    actor = next((a for a in scene.cast if a.id == actor_id), None)
    if actor is None:
        return REST
    library = library_for_rig(actor.rig_ref, assets)
    if library is None:
        return REST
    beat = next(
        (
            b for b in scene.beats
            if b.actor_id == actor_id and b.t_start - 1e-9 <= t_s < b.t_end - 1e-9
        ),
        None,
    )
    if beat is None:
        return library.resolve(None, None)
    return library.resolve(beat.actions.pose, beat.actions.emotion)


# Frames of pre-window history handed to rig bakes that ease steps (nine.py
# BAKE_HISTORY_FRAMES must not exceed this).
HISTORY_FRAMES = 8


def with_history(
    plan: dict, history_plan: dict, actor_id: str, flush_frames=()
) -> dict:
    """Prepend an actor's pre-window frames; rigs key only from ``start_frame``.

    ``flush_frames`` (video frames of in-window cuts / explicit flushes) ride
    along under the reserved ``_flush`` entry so a rig resets its easing at
    every enabled boundary, not just at the window start.
    """
    out = {ch: list(v) for ch, v in plan.items()}
    for (a, channel), values in history_plan.items():
        if a == actor_id and values:
            out[channel] = sorted(values + out.get(channel, []))
    if flush_frames:
        out["_flush"] = [(int(f), 0.0) for f in sorted(flush_frames)]
    return out


def layer_plan(
    plan: dict[str, list[tuple[int, float]]],
    rig_ref: str,
    pose: str,
    start_frame: int,
    frame_count: int,
    assets: Path | None = None,
) -> dict[str, list[tuple[int, float]]]:
    """Add a pose's absolute targets to a performance plan, clamped per frame.

    Spec: an idle channel's pose target REPLACES the neutral baseline and the
    performance curve is the delta on top (``perf + (pose - rest)``). Speech
    channels are passed through unchanged. Unknown poses fall back to rest.
    """
    library = library_for_rig(rig_ref, assets)
    if library is None:
        return plan
    try:
        offsets = library.offsets(pose)
    except KeyError:
        offsets = library.offsets(REST)
    actor = RIG_TO_ACTOR[rig_ref]
    specs = CHANNEL_SPECS[actor]
    out: dict[str, list[tuple[int, float]]] = {}
    for channel, keys in plan.items():
        if channel in SPEECH_CHANNELS or channel not in offsets:
            out[channel] = list(keys)
            continue
        rest = float(specs[channel]["rest"])
        delta = offsets[channel] - rest
        out[channel] = [
            (
                frame,
                clamp(channel, float(value) + delta, actor)
                if start_frame <= frame < start_frame + frame_count
                else float(value),
            )
            for frame, value in keys
        ]
    return out


# --- Blender-only operations ------------------------------------------------


def bake_pose_actions(repo_root: Path) -> list[str]:
    """Bake every library pose as a named Action on a hidden Empty node.

    Custom properties carry the pose's channel targets; constant keyframes at
    frame 1 make the Action exportable to glTF. Returns the baked Action names.
    """
    if not HAS_BPY:
        return []
    baked: list[str] = []
    for rig_ref, slug in RIG_TO_ACTOR.items():
        library = library_for_rig(rig_ref, repo_root / "assets" / "poses")
        if library is None:
            continue
        for pose_name, spec in library.poses.items():
            action_name = f"POSE_{slug}_{pose_name}"
            empty = bpy.data.objects.new(action_name, None)
            bpy.context.collection.objects.link(empty)
            empty.hide_render = True
            empty.hide_viewport = True
            empty["pose_rig"] = rig_ref
            empty["pose_name"] = pose_name
            for channel, value in spec.offsets.items():
                prop = f"pose_{channel}"
                empty[prop] = float(value)
            # glTF only exports animations with transform channels, not custom
            # property curves. A constant location key at frame 1 makes each
            # pose Action real in scene.glb; custom props carry the semantics.
            empty.location = (0.0, 1.0, 0.0)
            empty.keyframe_insert(data_path="location", frame=1)
            action = empty.animation_data.action if empty.animation_data else None
            if action is not None:
                action.name = action_name
                baked.append(action_name)
    return baked


def layered_performance_plan(
    plan: dict[tuple[str, str], list[tuple[int, float]]],
    scene,
    start_frame: int,
    frame_count: int,
    fps: int,
    lead_s: float,
    assets: Path | None = None,
    origin_s: float | None = None,
) -> dict[tuple[str, str], list[tuple[int, float]]]:
    """Layer beat poses onto a bake plan with intra-shot easing and cut snaps.

    The layered offset is the weighted sum over the *full* effective pose mix, so
    an interrupted blend into a third pose keeps the offset it had reached.
    ``origin_s`` is the scene time of performance frame 0 (see ``pose_mix_schedule``).
    """
    rigs = {actor.id: actor.rig_ref for actor in scene.cast}
    schedules: dict[str, dict[int, tuple[tuple[str, float], ...]]] = {}
    out: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for (actor_id, channel), keys in plan.items():
        rig_ref = rigs.get(actor_id)
        if rig_ref is None or not keys:
            out[(actor_id, channel)] = list(keys)
            continue
        library = library_for_rig(rig_ref, assets)
        if library is None or channel in SPEECH_CHANNELS:
            out[(actor_id, channel)] = list(keys)
            continue
        actor_slug = RIG_TO_ACTOR.get(rig_ref)
        specs = CHANNEL_SPECS.get(actor_slug, {}) if actor_slug else {}
        if channel not in specs:
            out[(actor_id, channel)] = list(keys)
            continue
        rest = float(specs[channel]["rest"])
        if actor_id not in schedules:
            max_f = max(start_frame + frame_count - 1, max(f for f, _ in keys))
            schedules[actor_id] = pose_mix_schedule(
                scene, actor_id, max_f, fps, lead_s, assets, origin_s
            )
        sched = schedules[actor_id]
        layered: list[tuple[int, float]] = []
        for frame, value in keys:
            if not (start_frame <= frame < start_frame + frame_count):
                layered.append((frame, float(value)))
                continue
            mix = sched.get(frame, ((REST, 1.0),))
            offs = [
                (library.offsets(p if p in library.poses else REST), w) for p, w in mix
            ]
            if not any(channel in off for off, _ in offs):
                layered.append((frame, float(value)))
                continue
            delta = sum(w * (off.get(channel, rest) - rest) for off, w in offs)
            layered.append((frame, clamp(channel, float(value) + delta, actor_slug)))
        out[(actor_id, channel)] = layered
    return out


def gltf_export_kwargs(start_frame: int) -> dict:
    """GLB export options; offset shots crop pre-frame-0 history keys.

    Easing history keys sit before the render window; the exporter's default
    SLIDE of negative frames fails in add_slide_data on offset shots.
    """
    kwargs = {"export_format": "GLB", "export_animations": True}
    if start_frame > 0:
        kwargs["export_negative_frame"] = "CROP"
    return kwargs


def director_bake_and_export(
    out_dir: Path,
    scene,
    actor_objects: dict,
    fps: int,
    start_frame: int,
    frame_count: int,
    lead_s: float,
    cues_path: object,
    perf_path: object,
    perf: object,
    baked_count: int,
    repo_root: Path,
    start_s: float | None = None,
    allow_placeholder_rigs: bool = False,
) -> list[str]:
    """Bake layered performance, pose Actions and the GLB export in one call.

    ``start_s`` is the render window's scene start. Performance frame ``f`` shows
    scene time ``start_s + (f - start_frame) / fps`` (the camera's sampling grid),
    so pose layering and history flushes use that origin instead of the
    performance-frame grid. Omitted, the origin falls back to ``-lead_s``.
    """
    import sys

    for entry in (str(repo_root), str(repo_root / "blender")):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    from ops_perform import (
        bake_actor_action,
        build_bake_plan,
        create_proxies,
        dispatch_rig_bake,
        proxy_plan,
    )

    if baked_count and perf is not None:
        # Sample easing history before the window so a focused preview matches
        # the same frame of a full-shot render.
        origin_s = None if start_s is None else start_s - start_frame / fps
        h0 = max(0, start_frame - HISTORY_FRAMES)
        full = build_bake_plan(perf, h0, frame_count + start_frame - h0)
        full = layered_performance_plan(
            full, scene, h0, frame_count + start_frame - h0, fps, lead_s,
            origin_s=origin_s,
        )
        flushes = history_flush_frames(scene, fps, lead_s, origin_s)
        plan = {
            k: [(f, v) for f, v in keys if f >= start_frame] for k, keys in full.items()
        }
        history_plan = trim_history_at_cuts(
            {k: [(f, v) for f, v in keys if f < start_frame] for k, keys in full.items()},
            flushes,
            start_frame,
        )
        window_flushes = sorted(
            f for f in flushes if start_frame <= f < start_frame + frame_count
        )
        proxies = proxy_plan(set(actor_objects))
        for actor_id, obj in actor_objects.items():
            actor_plan = {
                channel: values
                for (a, channel), values in plan.items()
                if a == actor_id
            }
            if not actor_plan:
                continue
            rig_ref = getattr(obj, "get", lambda _k: None)("slate_rig")
            rigged = bool(rig_ref) and dispatch_rig_bake(
                obj,
                str(rig_ref),
                with_history(actor_plan, history_plan, actor_id, window_flushes),
                start_frame,
                allow_placeholder_rigs=allow_placeholder_rigs,
            )
            proxy_objs = (
                {} if rigged else create_proxies(obj, actor_id, proxies.get(actor_id, []))
            )
            bake_actor_action(obj, actor_id, actor_plan, proxy_objs, start_frame)

    baked = bake_pose_actions(repo_root)

    glb_path = out_dir / "scene.glb"
    bpy.ops.export_scene.gltf(filepath=str(glb_path), **gltf_export_kwargs(start_frame))
    print(f"Exported {glb_path}")
    return baked
