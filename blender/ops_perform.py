"""Bake performance.json channel curves onto Blender placeholder cards.

Kept out of director.py so that module stays under the 400-LOC rule (ARCHITECTURE.md).
All bpy access is local to the functions that actually need it; the pure helpers
above them run under pytest with no Blender installed.

Output is Godot-ready: one baked Action per actor with per-frame keyframes on
custom properties named ``perf_<channel>``. No drivers, no expressions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# Isolate bpy imports: only available when running inside Blender.
try:
    import bpy

    HAS_BPY = True
except ImportError:
    bpy = None  # type: ignore[assignment]
    HAS_BPY = False


@dataclass(frozen=True)
class Performance:
    fps: int
    actors: dict[str, dict[str, list[tuple[int, float]]]]


def resolve_performance_path(
    explicit: Path | None, cues_path: Path | None
) -> Path | None:
    """Find performance.json: explicit flag, else next to the scene's cues_ref."""
    if explicit is not None:
        return explicit
    if cues_path is None:
        return None
    candidate = cues_path.parent / "performance.json"
    return candidate if candidate.is_file() else None


def load_performance(path: Path) -> Performance:
    """Load and validate the v1 performance artifact."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != 1:
        raise ValueError(
            f"{path}: unsupported performance version {data.get('version')!r}; expected 1"
        )
    fps = data.get("fps")
    if not isinstance(fps, int) or fps <= 0:
        raise ValueError(f"{path}: fps must be a positive integer, got {fps!r}")
    actors: dict[str, dict[str, list[tuple[int, float]]]] = {}
    for actor, channels in data.get("actors", {}).items():
        actors[actor] = {}
        for channel, keys in channels.items():
            pairs = [(int(frame), float(value)) for frame, value in keys]
            actors[actor][channel] = sorted(pairs, key=lambda kv: kv[0])
    return Performance(fps=fps, actors=actors)


def channel_value_at(keys: list[tuple[int, float]], frame: int) -> float:
    """Sample a key curve: zero before the first key, hold after the last.

    Performance curves start when an actor first appears (e.g. Ferrum's first
    key is frame 333). Holding that value backwards would light Ferrum's grille
    during Nine's opening turn, so the pre-key default is the speech rest (0).
    """
    if not keys or frame < keys[0][0]:
        return 0.0
    if frame >= keys[-1][0]:
        return keys[-1][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:], strict=False):
        if f0 <= frame <= f1:
            span = f1 - f0
            if span <= 0:
                return v1
            ratio = (frame - f0) / span
            return v0 + (v1 - v0) * ratio
    return keys[-1][1]


def build_bake_plan(
    perf: Performance, start_frame: int, frame_count: int
) -> dict[tuple[str, str], list[tuple[int, float]]]:
    """Map scene frames to render frames, keeping only the rendered window.

    ``start_frame`` is a 1-based scene frame; render frame 1 is that scene frame.
    Keys are sampled every rendered frame so interpolation is exact and no
    driver or expression survives export.
    """
    plan: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for actor, channels in perf.actors.items():
        for channel, keys in channels.items():
            baked = [
                (render_frame, channel_value_at(keys, start_frame + render_frame - 1))
                for render_frame in range(1, frame_count + 1)
            ]
            if baked:
                plan[(actor, channel)] = baked
    return plan


def proxy_plan(actor_ids: set[str]) -> dict[str, list[str]]:
    """Which visible proxy channels each placeholder actor needs."""
    supported = {"nine": ["jaw", "push"], "ferrum": ["grille", "head_lift"]}
    return {actor: channels for actor, channels in supported.items() if actor in actor_ids}


# --- Blender-side operations ------------------------------------------------

def _prop_name(channel: str) -> str:
    return f"perf_{channel}"


def create_proxies(actor_obj, actor_id: str, channels: list[str]):
    """Create simple visible proxy meshes parented to the actor card.

    Nine's jaw is a bar under the label that drops and stretches with `jaw`.
    Ferrum's grille is a strip that fills bottom-up with `grille`. Both use
    plain meshes + materials (Workbench MATERIAL colour makes them legible).
    """
    if not HAS_BPY or actor_obj is None:
        return {}
    proxies: dict[str, object] = {}
    base = actor_obj.location
    if "jaw" in channels:
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(base.x, base.y - 0.04, base.z + 0.12),
        )
        jaw = bpy.context.active_object
        jaw.name = f"Proxy_{actor_id}_jaw"
        jaw.scale = (0.32, 0.02, 0.05)
        mat = bpy.data.materials.new(f"{jaw.name}_mat")
        mat.diffuse_color = (1.0, 0.85, 0.25, 1.0)
        jaw.data.materials.append(mat)
        # World-space placement: actor cards never move, so parenting would
        # only re-offset these coordinates and push the proxy off-camera.
        proxies["jaw"] = jaw
    if "grille" in channels:
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(base.x, base.y - 0.04, base.z),
        )
        grille = bpy.context.active_object
        grille.name = f"Proxy_{actor_id}_grille"
        grille.scale = (0.30, 0.02, 0.004)
        mat = bpy.data.materials.new(f"{grille.name}_mat")
        mat.diffuse_color = (0.2, 0.9, 1.0, 1.0)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Emission Color"].default_value = (0.2, 0.9, 1.0, 1.0)
            bsdf.inputs["Emission Strength"].default_value = 2.0
        grille.data.materials.append(mat)
        proxies["grille"] = grille
    if "head_lift" in channels:
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(base.x, base.y - 0.04, base.z + 0.62),
        )
        head = bpy.context.active_object
        head.name = f"Proxy_{actor_id}_head_lift"
        head.scale = (0.22, 0.02, 0.04)
        mat = bpy.data.materials.new(f"{head.name}_mat")
        mat.diffuse_color = (1.0, 0.6, 0.95, 1.0)
        head.data.materials.append(mat)
        proxies["head_lift"] = head
    return proxies


def bake_actor_action(actor_obj, actor_id: str, plan, proxies: dict[str, object]) -> None:
    """Insert one baked Action per actor on custom properties + proxy transforms."""
    if not HAS_BPY or actor_obj is None:
        return
    for channel, values in plan.items():
        prop = _prop_name(channel)
        for frame, value in values:
            actor_obj[prop] = float(value)
            actor_obj.keyframe_insert(data_path=f'["{prop}"]', frame=frame)

        proxy = proxies.get(channel)
        if proxy is None:
            continue
        for frame, value in values:
            if channel == "jaw":
                # Mouth proxy drops and stretches as the jaw opens.
                proxy.location.z = actor_obj.location.z + 0.12 - float(value) * 0.14
                proxy.scale.z = 0.05 + float(value) * 0.16
                proxy.keyframe_insert(data_path="location", frame=frame)
                proxy.keyframe_insert(data_path="scale", frame=frame)
            elif channel == "grille":
                # Bottom-up fill: grow height from the card's lower edge.
                h = max(0.004, float(value) * 0.55)
                proxy.scale.z = h
                proxy.location.z = actor_obj.location.z - 0.275 + h / 2
                proxy.keyframe_insert(data_path="scale", frame=frame)
                proxy.keyframe_insert(data_path="location", frame=frame)
            elif channel == "head_lift":
                proxy.location.z = actor_obj.location.z + 0.62 + float(value) * 0.06
                proxy.keyframe_insert(data_path="location", frame=frame)
            elif channel == "push":
                proxy.scale.x = float(value)
                proxy.keyframe_insert(data_path="scale", frame=frame)

    # Give each actor's baked Action an identifying name (Blender 4.4+ slots too).
    anim = actor_obj.animation_data
    if anim is not None and anim.action is not None:
        anim.action.name = f"BAKE_{actor_id}"


def bake_performance(
    actor_objects: dict[str, object],
    performance: Path,
    start_frame: int,
    frame_count: int,
) -> int:
    """Load and bake a performance file onto the actor placeholder objects.

    Returns the number of actors baked. Skips silently when the file is absent
    (sample scenes have no performance).
    """
    if not HAS_BPY or not performance.is_file():
        return 0
    perf = load_performance(performance)
    plan = build_bake_plan(perf, start_frame, frame_count)
    proxies_by_actor = proxy_plan(set(actor_objects))
    baked = 0
    for actor_id, obj in actor_objects.items():
        actor_plan = {ch: vals for (a, ch), vals in plan.items() if a == actor_id}
        if not actor_plan:
            continue
        proxies = create_proxies(obj, actor_id, proxies_by_actor.get(actor_id, []))
        bake_actor_action(obj, actor_id, actor_plan, proxies)
        baked += 1
    print(f"Baked performance: {baked} actors, {len(plan)} channels from {performance}")
    return baked
