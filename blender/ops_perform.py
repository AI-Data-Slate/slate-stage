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

# The stub camera sits above each card looking down at the origin, so vertical
# card-face proxies would be edge-on. Proxies are flat slabs in the XY plane,
# lifted just above the card, with the acting value mapped to their Y extent.
PROXY_Z = 0.22
PROXY_BASE_Y = -0.32


def _prop_name(channel: str) -> str:
    return f"perf_{channel}"


def _slab(name: str, location, scale, color, emissive: bool = False):
    """Create a flat, brightly coloured proxy slab in world space."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    mat = bpy.data.materials.new(f"{name}_mat")
    mat.diffuse_color = (*color, 1.0)
    if emissive:
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
            bsdf.inputs["Emission Strength"].default_value = 2.0
    obj.data.materials.append(mat)
    return obj


def create_proxies(actor_obj, actor_id: str, channels: list[str]):
    """Create simple visible proxy meshes next to the actor card."""
    if not HAS_BPY or actor_obj is None:
        return {}
    proxies: dict[str, object] = {}
    base = actor_obj.location
    z = base.z + PROXY_Z
    if "jaw" in channels:
        # Nine: yellow mouth slab that drops toward the card as the jaw opens.
        proxies["jaw"] = _slab(
            f"Proxy_{actor_id}_jaw",
            (base.x, base.y + 0.12, z),
            (0.34, 0.14, 0.02),
            (1.0, 0.82, 0.15),
        )
    if "grille" in channels:
        # Ferrum: cyan strip that fills upward (in +Y from the overhead view).
        proxies["grille"] = _slab(
            f"Proxy_{actor_id}_grille",
            (base.x, base.y + PROXY_BASE_Y + 0.01, z),
            (0.30, 0.02, 0.02),
            (0.15, 0.92, 1.0),
            emissive=True,
        )
    if "head_lift" in channels:
        proxies["head_lift"] = _slab(
            f"Proxy_{actor_id}_head_lift",
            (base.x, base.y + 0.38, z),
            (0.24, 0.08, 0.02),
            (1.0, 0.55, 0.95),
        )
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
            v = float(value)
            if channel == "jaw":
                proxy.location.y = actor_obj.location.y + 0.12 - v * 0.22
                proxy.scale.y = 0.14 + v * 0.14
                proxy.keyframe_insert(data_path="location", frame=frame)
                proxy.keyframe_insert(data_path="scale", frame=frame)
            elif channel == "grille":
                h = max(0.02, v * 0.56)
                proxy.scale.y = h
                proxy.location.y = actor_obj.location.y + PROXY_BASE_Y + h / 2
                proxy.keyframe_insert(data_path="scale", frame=frame)
                proxy.keyframe_insert(data_path="location", frame=frame)
            elif channel == "head_lift":
                proxy.location.y = actor_obj.location.y + 0.38 + v * 0.06
                proxy.keyframe_insert(data_path="location", frame=frame)
            elif channel == "push":
                proxy.scale.x = v
                proxy.keyframe_insert(data_path="scale", frame=frame)

    # Give each actor's baked Action an identifying name.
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
