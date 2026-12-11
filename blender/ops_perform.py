"""Bake performance.json channel curves onto Blender placeholder cards.

Kept out of director.py so that module stays under the 400-LOC rule (ARCHITECTURE.md).
All bpy access is local to the functions that actually need it; the pure helpers
above them run under pytest with no Blender installed.

Output is Godot-ready: one baked Action per actor with per-frame keyframes on
custom properties named ``perf_<channel}``. No drivers, no expressions.

Frames in performance.json are *video* frames (scene audio time + cues.lead_s),
0-based, per docs/PERFORMANCE_FORMAT.md. ``scene_start_frame`` maps a scene-time
offset to that index using the same rule as slate_stage.perform.curves.frame_at.
"""

from __future__ import annotations

import bisect
import json
import math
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


def frame_at(time_s: float, fps: int, lead_s: float) -> int:
    """0-based video frame for a scene-audio time (matches perform.curves.frame_at)."""
    return max(0, math.floor((time_s + lead_s) * fps + 0.5))


def scene_start_frame(start_s: float, fps: int, lead_s: float) -> int:
    """0-based performance frame sampled by render frame 1 for ``--start``."""
    return frame_at(start_s, fps, lead_s)


def read_lead_s(cues_path: Path | None) -> float:
    """Read lead_s from a cues.json; missing cues means no audio lead (0.0)."""
    if cues_path is None or not cues_path.is_file():
        return 0.0
    data = json.loads(cues_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{cues_path}: cues.json must be an object")
    lead = data.get("lead_s", 0.0)
    if isinstance(lead, bool) or not isinstance(lead, (int, float)) or not math.isfinite(lead):
        raise ValueError(f"{cues_path}: lead_s must be a finite number, got {lead!r}")
    return float(lead)


def resolve_performance_path(
    explicit: Path | None, cues_path: Path | None
) -> Path | None:
    """Find performance.json: explicit flag, else next to the scene's cues_ref.

    An explicit path must exist (a mistyped path is an error). The auto-resolved
    path may be absent: sample scenes without a performance artifact skip baking.
    """
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"--performance file not found: {explicit}")
        return explicit
    if cues_path is None:
        return None
    candidate = cues_path.parent / "performance.json"
    return candidate if candidate.is_file() else None


def load_performance(path: Path) -> Performance:
    """Load and validate the v1 performance artifact with clear errors."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: performance.json must be a JSON object")
    if data.get("version") != 1:
        raise ValueError(
            f"{path}: unsupported performance version {data.get('version')!r}; expected 1"
        )
    fps = data.get("fps")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError(f"{path}: fps must be a positive integer, got {fps!r}")
    raw_actors = data.get("actors")
    if not isinstance(raw_actors, dict):
        raise ValueError(f"{path}: actors must be an object")
    actors: dict[str, dict[str, list[tuple[int, float]]]] = {}
    for actor, channels in raw_actors.items():
        if not isinstance(actor, str) or not isinstance(channels, dict):
            raise ValueError(f"{path}: actors[{actor!r}] must be an object of channels")
        actors[actor] = {}
        for channel, keys in channels.items():
            if not isinstance(channel, str) or not isinstance(keys, list):
                raise ValueError(
                    f"{path}: actors[{actor!r}][{channel!r}] must be an array "
                    "of [frame, value] pairs"
                )
            pairs: list[tuple[int, float]] = []
            for key in keys:
                if (
                    not isinstance(key, (list, tuple))
                    or len(key) != 2
                    or isinstance(key[0], bool)
                    or not isinstance(key[0], int)
                    or isinstance(key[1], bool)
                    or not isinstance(key[1], (int, float))
                    or not math.isfinite(key[1])
                ):
                    raise ValueError(
                        f"{path}: actors[{actor!r}][{channel!r}] has malformed key {key!r}"
                    )
                pairs.append((key[0], float(key[1])))
            pairs.sort(key=lambda kv: kv[0])
            if any(a[0] == b[0] for a, b in zip(pairs, pairs[1:], strict=False)):
                raise ValueError(
                    f"{path}: actors[{actor!r}][{channel!r}] has duplicate frames"
                )
            actors[actor][channel] = pairs
    return Performance(fps=fps, actors=actors)


def channel_value_at(keys: list[tuple[int, float]], frame: int) -> float:
    """Sample a key curve: zero before the first key, hold after the last.

    Performance curves start when an actor first appears (e.g. Ferrum's first
    key is frame 333). Holding that value backwards would light Ferrum's grille
    during Nine's opening turn, so the pre-key default is the speech rest (0).
    Uses binary search so full-scene bakes are not O(frames x keys).
    """
    if not keys or frame < keys[0][0]:
        return 0.0
    frames = [pair[0] for pair in keys]
    idx = bisect.bisect_right(frames, frame) - 1
    if idx < 0:
        return 0.0
    if idx >= len(keys) - 1:
        return keys[-1][1]
    f0, v0 = keys[idx]
    f1, v1 = keys[idx + 1]
    span = f1 - f0
    if span <= 0:
        return v1
    return v0 + (v1 - v0) * ((frame - f0) / span)


def build_bake_plan(
    perf: Performance, start_frame: int, frame_count: int
) -> dict[tuple[str, str], list[tuple[int, float]]]:
    """Map performance frames to render frames, keeping only the rendered window.

    ``start_frame`` is the 0-based performance frame sampled by render frame 1
    (see ``scene_start_frame``). Keys are sampled every rendered frame so
    interpolation is exact and no driver or expression survives export.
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

# The stub camera looks toward -Y from y=-8 with a shallow elevation, so
# proxies must be upright slabs just in front of the card (negative Y),
# not horizontal ones (those would be edge-on).
PROXY_Y_OFFSET = -0.06
GRILLE_BASE_Z = -0.48
PUSH_BASE_SCALE_X = 0.36


def _prop_name(channel: str) -> str:
    return f"perf_{channel}"


def _slab(name: str, location, scale, color):
    """Create a brightly coloured upright proxy slab in world space."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    mat = bpy.data.materials.new(f"{name}_mat")
    mat.diffuse_color = (*color, 1.0)
    obj.data.materials.append(mat)
    return obj


def create_proxies(actor_obj, actor_id: str, channels: list[str]):
    """Create simple visible proxy meshes in front of the actor card."""
    if not HAS_BPY or actor_obj is None:
        return {}
    proxies: dict[str, object] = {}
    base = actor_obj.location
    front = base.y + PROXY_Y_OFFSET
    if "jaw" in channels:
        # Nine: yellow mouth bar under the label that drops as the jaw opens.
        proxies["jaw"] = _slab(
            f"Proxy_{actor_id}_jaw",
            (base.x, front, base.z + 0.16),
            (0.36, 0.03, 0.10),
            (1.0, 0.82, 0.15),
        )
    if "push" in channels:
        # Nine: green push meter; rest push=1.0 -> normal width, 1.05 -> +5%.
        proxies["push"] = _slab(
            f"Proxy_{actor_id}_push",
            (base.x, front, base.z - 0.16),
            (PUSH_BASE_SCALE_X, 0.03, 0.06),
            (0.35, 1.0, 0.45),
        )
    if "grille" in channels:
        # Ferrum: cyan strip that fills upward from the card's lower edge.
        proxies["grille"] = _slab(
            f"Proxy_{actor_id}_grille",
            (base.x, front, base.z + GRILLE_BASE_Z + 0.01),
            (0.30, 0.03, 0.02),
            (0.15, 0.92, 1.0),
        )
    if "head_lift" in channels:
        proxies["head_lift"] = _slab(
            f"Proxy_{actor_id}_head_lift",
            (base.x, front, base.z + 0.40),
            (0.24, 0.03, 0.05),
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
                proxy.location.z = actor_obj.location.z + 0.16 - v * 0.16
                proxy.scale.z = 0.10 + v * 0.18
                proxy.keyframe_insert(data_path="location", frame=frame)
                proxy.keyframe_insert(data_path="scale", frame=frame)
            elif channel == "grille":
                h = max(0.02, v * 0.92)
                proxy.scale.z = h
                proxy.location.z = actor_obj.location.z + GRILLE_BASE_Z + h / 2
                proxy.keyframe_insert(data_path="scale", frame=frame)
                proxy.keyframe_insert(data_path="location", frame=frame)
            elif channel == "head_lift":
                proxy.location.z = actor_obj.location.z + 0.40 + v * 0.10
                proxy.keyframe_insert(data_path="location", frame=frame)
            elif channel == "push":
                # push is a scale factor (rest 1.0); multiply the base width so
                # the slab never collapses to zero width.
                proxy.scale.x = PUSH_BASE_SCALE_X * v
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
    expected_fps: int | None = None,
) -> int:
    """Load and bake a performance file onto the actor placeholder objects.

    Returns the number of actors baked. Callers skip absent auto-resolved files;
    an explicit path is checked by ``resolve_performance_path``. Raises on an
    fps mismatch so curves can never be silently mistimed against the scene.
    """
    if not HAS_BPY:
        return 0
    perf = load_performance(performance)
    if expected_fps is not None and perf.fps != expected_fps:
        raise ValueError(
            f"{performance}: fps {perf.fps} does not match scene fps {expected_fps}"
        )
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
    return baked
