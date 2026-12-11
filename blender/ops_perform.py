"""Bake performance.json channel curves onto Blender placeholder cards.

Kept out of director.py so that module stays under the 400-LOC rule (ARCHITECTURE.md).
All bpy access is local to the functions that actually need it; the pure helpers
above them run under pytest with no Blender installed.

Output is Godot-ready: one baked Action per actor with per-frame keyframes on
custom properties named ``perf_<channel>``. No drivers, no expressions.

Frames in performance.json are *video* frames (scene audio time + cues.lead_s),
0-based, per docs/PERFORMANCE_FORMAT.md. ``scene_start_frame`` maps a scene-time
offset to that index using the same rule as slate_stage.perform.curves.frame_at.
"""

from __future__ import annotations

import bisect
import json
import math
import sys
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
    if data.get("version") != 1 or isinstance(data.get("version"), bool):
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


def channel_rest(actor: str, channel: str) -> float:
    """Rest value for a channel, from the same spec table the producer uses.

    Curves are sample-and-hold step curves: frames before the first key carry
    the channel's rest (Nine ``push`` rests at 1.0, Ferrum ``monocle_iris`` at
    0.7). Falling back to 0.0 would bake a collapsed push proxy and a closed
    iris where the source artifact is neutral.
    """
    try:
        from slate_stage.perform.channels import CHANNEL_SPECS

        return float(CHANNEL_SPECS[actor][channel]["rest"])
    except (ImportError, KeyError):
        return 0.0


def channel_value_at(
    keys: list[tuple[int, float]], frame: int, rest: float = 0.0
) -> float:
    """Sample a step curve: ``rest`` before the first key, hold after each key.

    The producer (``slate_stage.perform.curves.held``) and the sync gate
    (``slate_stage.qa.sync.value_at``) both treat keys as absolute values
    held until the next key; interpolating here would bake values the source
    artifact never had (review round 2, EP09 frames 316/620).
    """
    if not keys or frame < keys[0][0]:
        return rest
    frames = [pair[0] for pair in keys]
    idx = bisect.bisect_right(frames, frame) - 1
    if idx < 0:
        return rest
    return keys[idx][1]


@dataclass(frozen=True)
class StepCurve:
    """Pre-indexed sample-and-hold curve: O(log keys) per lookup."""

    frames: tuple[int, ...]
    values: tuple[float, ...]
    rest: float = 0.0

    @classmethod
    def from_keys(cls, keys: list[tuple[int, float]], rest: float = 0.0) -> StepCurve:
        return cls(
            frames=tuple(k for k, _ in keys),
            values=tuple(v for _, v in keys),
            rest=rest,
        )

    def at(self, frame: int) -> float:
        idx = bisect.bisect_right(self.frames, frame) - 1
        return self.values[idx] if idx >= 0 else self.rest


def build_bake_plan(
    perf: Performance, start_frame: int, frame_count: int
) -> dict[tuple[str, str], list[tuple[int, float]]]:
    """Sample the rendered window, keyed by 0-based video (performance) frame.

    ``start_frame`` is the 0-based performance frame sampled by render frame 1
    (see ``scene_start_frame``). Returned frame numbers are video frames, so
    a baked plan can be fed straight into ``slate_stage.qa.sync.check_sync``;
    ``bake_actor_action`` maps each video frame to a Blender render frame with
    ``(video_frame - start_frame) + 1`` so keys stay inside the rendered range.
    """
    plan: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for actor, channels in perf.actors.items():
        for channel, keys in channels.items():
            curve = StepCurve.from_keys(keys, channel_rest(actor, channel))
            baked = [
                (start_frame + i, curve.at(start_frame + i))
                for i in range(frame_count)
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
            (0.44, 0.03, 0.10),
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
            (0.42, 0.03, 0.02),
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


def bake_actor_action(
    actor_obj, actor_id: str, plan, proxies: dict[str, object], start_frame: int
) -> None:
    """Insert one baked Action per actor on custom properties + proxy transforms.

    ``plan`` carries 0-based *video* frames (``build_bake_plan`` output). The
    director renders Blender frames 1..N, where render frame 1 samples the
    video frame ``start_frame``. Map every key with
    ``render_frame = video_frame - start_frame + 1``; keying at ``video_frame+1``
    would place ADEPT-window keys far outside the rendered range.
    """

    def render_frame(video_frame: int) -> int:
        return video_frame - start_frame + 1

    if not HAS_BPY or actor_obj is None:
        return
    for channel, values in plan.items():
        prop = _prop_name(channel)
        for frame, value in values:
            frame = render_frame(frame)
            actor_obj[prop] = float(value)
            actor_obj.keyframe_insert(data_path=f'["{prop}"]', frame=frame)

        proxy = proxies.get(channel)
        if proxy is None:
            continue
        for frame, value in values:
            frame = render_frame(frame)
            v = float(value)
            if channel == "jaw":
                proxy.location.z = actor_obj.location.z + 0.16 - v * 0.24
                proxy.scale.z = 0.16 + v * 0.44
                proxy.keyframe_insert(data_path="location", frame=frame)
                proxy.keyframe_insert(data_path="scale", frame=frame)
            elif channel == "grille":
                h = max(0.03, v * 1.3)  # visibly fills the lower half of the card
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


def load_rig_module(rig_ref: str):
    """Lazy rig import from the registry, never required for placeholder bakes."""
    from rigs.registry import load_rig_module as _load

    return _load(rig_ref)


def dispatch_rig_bake(actor_obj, rig_ref: str, plan: dict[str, list], start_frame: int) -> bool:
    """Hand channel keys to the rig's bake; False means use proxy slabs."""
    if "slate_rig" not in actor_obj:
        return False
    module = load_rig_module(rig_ref)
    if module is None or not callable(getattr(module, "bake", None)):
        return False
    try:
        module.bake(actor_obj, plan, start_frame)
        return True
    except Exception as exc:  # a rig bug must never kill the render
        print(f"[ops_perform] rig bake failed for {rig_ref}: {exc}", file=sys.stderr)
        return False


def bake_performance(
    actor_objects: dict[str, object],
    performance: Path,
    start_frame: int,
    frame_count: int,
    expected_fps: int | None = None,
    perf: Performance | None = None,
) -> int:
    """Load and bake a performance file onto the actor placeholder objects.

    Returns the number of actors baked. Callers skip absent auto-resolved files;
    an explicit path is checked by ``resolve_performance_path``. Raises on an
    fps mismatch so curves can never be silently mistimed against the scene.
    ``perf`` lets the CLI pass an already-validated artifact so every parse
    stays inside its guarded input path.
    """
    if not HAS_BPY:
        return 0
    loaded = perf if perf is not None else load_performance(performance)
    if expected_fps is not None and loaded.fps != expected_fps:
        raise ValueError(
            f"{performance}: fps {loaded.fps} does not match scene fps {expected_fps}"
        )
    plan = build_bake_plan(loaded, start_frame, frame_count)
    proxies_by_actor = proxy_plan(set(actor_objects))
    baked = 0
    for actor_id, obj in actor_objects.items():
        actor_plan = {ch: vals for (a, ch), vals in plan.items() if a == actor_id}
        if not actor_plan:
            continue
        rig_ref = getattr(obj, "get", lambda _k: None)("slate_rig")
        rigged = bool(rig_ref) and dispatch_rig_bake(obj, str(rig_ref), actor_plan, start_frame)
        proxies = {} if rigged else create_proxies(
            obj, actor_id, proxies_by_actor.get(actor_id, [])
        )
        bake_actor_action(obj, actor_id, actor_plan, proxies, start_frame)
        baked += 1
    return baked
