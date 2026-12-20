"""Per-setup actor staging and 2.5D host lighting for the director.

``build_stage_actors`` places each cast member on its setup's ``cast_marks`` (world
position, uniform scale, rig variant); ``add_host_lights`` adds a warm key and a cool
rim per actor, light-linked to that actor only so the set plate is untouched.

bpy imports are isolated so pytest can import this module without Blender.
"""

from __future__ import annotations

import math

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pragma: no cover - exercised only outside Blender
    HAS_BPY = False
    bpy = None  # type: ignore

HOST_LIGHT_GAIN_MAX = 100.0
KEY_ENERGY, KEY_COLOR, KEY_RADIUS = 25.0, (1.0, 0.72, 0.42), 0.35
RIM_ENERGY, RIM_COLOR, RIM_RADIUS = 12.0, (0.45, 0.62, 1.0), 0.45


def _build_actor(*args, **kwargs):
    from rigs.registry import build_actor

    return build_actor(*args, **kwargs)


def build_stage_actors(
    scene, setup, repo_root, placeholder_fn, art_root=None, *, allow_placeholder_rigs: bool = False
) -> dict:
    """Build every cast member; returns ``{actor_id: root_object}``."""
    marks = getattr(setup, "cast_marks", None) or {}
    out: dict[str, object] = {}
    for actor in scene.cast:
        mark = marks.get(actor.id)
        x = -2.0 if actor.facing == "right" else 2.0
        variant = (mark.rig_variant or actor.rig_variant) if mark is not None else actor.rig_variant
        card = _build_actor(
            actor.id,
            actor.rig_ref,
            repo_root,
            (0.0, 0.0, 0.0) if mark is not None else (x, 0.0, 0.0),
            variant=variant,
            art_root=art_root,
            allow_placeholder_rigs=allow_placeholder_rigs,
        )
        if card is None and not allow_placeholder_rigs:
            raise RuntimeError(f"actor {actor.id}: {actor.rig_ref} returned no root")
        if card is not None:
            if mark is not None:
                # Mark scale/position override the rig's default lift (no double lift).
                card.scale = (mark.scale, mark.scale, mark.scale)
                card.location = mark.position
        else:
            # Placeholders stand ON the floor (centre at half height) like the rigs.
            pos = (
                (mark.position[0], mark.position[1], mark.position[2] + 0.5 * mark.scale)
                if mark is not None
                else (x, 0.0, 0.5)
            )
            card = placeholder_fn(f"Actor_{actor.id}", pos, actor_id=actor.id, facing=actor.facing)
            if card is not None and mark is not None:
                card.scale = (mark.scale, mark.scale, mark.scale)
        if card is not None:
            out[actor.id] = card
    return out


# Review #49: ~20 % of EP16 host frames were underlit on the 3D-screen chapel. That set lights
# its hosts at (key, rim) x gain by default; an explicit --host-light-gain still wins, and the
# module defaults above (and every other set) are unchanged.
# The chapel pass (``chapel_math.LIFTED_SETS``, which now includes this set) lifts the default host
# lights itself, so no per-set gain here: a second gain would multiply the chapel boost.
SET_DEFAULT_HOST_GAIN: dict[str, tuple[float, float]] = {}


def default_host_light_gain(set_ref: str | None) -> tuple[float, float]:
    return SET_DEFAULT_HOST_GAIN.get(set_ref or "", (1.0, 1.0))


def parse_host_light_gain(text: str | None) -> tuple[float, float]:
    """``"KEY,RIM"`` -> ``(key_gain, rim_gain)``; ``None`` -> ``(1.0, 1.0)``."""
    if text is None:
        return 1.0, 1.0
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"host light gain must be KEY,RIM; got {text!r}")
    key, rim = float(parts[0]), float(parts[1])
    for gain in (key, rim):
        if not math.isfinite(gain) or not 0 < gain <= HOST_LIGHT_GAIN_MAX:
            raise ValueError(
                f"host light gains must be finite and in (0, {HOST_LIGHT_GAIN_MAX:g}]; got {text!r}"
            )
    return key, rim


def check_host_light_volume(value: float) -> float:
    """Volume-scatter factor for the host lights: finite and >= 0."""
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"host light volume must be finite and >= 0; got {value!r}")
    return value


def host_light_specs(
    actors_meta: list[dict],
    key_gain: float = 1.0,
    rim_gain: float = 1.0,
    volume_factor: float = 1.0,
) -> list[dict]:
    """Two shadowless POINT lights per actor: warm key + cool rim (pure Python).

    ``key_gain``/``rim_gain`` scale energy and ``volume_factor`` is the lights'
    volume-scatter contribution; the defaults reproduce the global look.
    """
    specs: list[dict] = []
    for meta in actors_meta:
        px, py, pz = meta["position"]
        h = meta["height_m"]
        sign_x = -1.0 if meta["facing"] == "right" else 1.0
        specs.append(
            {
                "actor_id": meta["id"],
                "name": f"HostKey_{meta['id']}",
                "energy": KEY_ENERGY * key_gain,
                "volume_factor": volume_factor,
                "color": KEY_COLOR,
                "radius": KEY_RADIUS,
                "location": (px - 0.8 * sign_x, py - 1.2, pz + 1.1 * h),
            }
        )
        specs.append(
            {
                "actor_id": meta["id"],
                "name": f"HostRim_{meta['id']}",
                "energy": RIM_ENERGY * rim_gain,
                "volume_factor": volume_factor,
                "color": RIM_COLOR,
                "radius": RIM_RADIUS,
                "location": (px + 0.9 * sign_x, py - 0.8, pz + 1.3 * h),
            }
        )
    return specs


def _actor_receiver_collection(actor_id: str, root):
    coll = bpy.data.collections.new(f"Host_light_receivers_{actor_id}")
    for obj in (root, *getattr(root, "children_recursive", [])):
        coll.objects.link(obj)
    return coll


def add_host_lights(
    scene,
    actor_objects,
    setup,
    manifests=None,
    key_gain: float = 1.0,
    rim_gain: float = 1.0,
    volume_factor: float = 1.0,
) -> None:
    if not HAS_BPY or not hasattr(bpy.types, "ObjectLightLinking"):
        print("[staging] ObjectLightLinking unavailable; skipping host lights (set plate parity)")
        return
    from slate_stage.rigs.manifest import load_manifest
    from slate_stage.rigs.paths import manifest_path

    marks = getattr(setup, "cast_marks", None) or {}
    meta: list[dict] = []
    for actor in scene.cast:
        root = actor_objects.get(actor.id)
        if root is None:
            continue
        scale = marks[actor.id].scale if actor.id in marks else 1.0
        manifest = (manifests or {}).get(actor.rig_ref)
        if manifest is None:
            try:
                manifest = load_manifest(manifest_path(actor.rig_ref))
            except (OSError, ValueError):
                manifest = None
        meta.append(
            {
                "id": actor.id,
                "facing": actor.facing,
                "position": tuple(root.location),
                "height_m": (manifest.height_m if manifest else 1.0) * scale,
            }
        )
    for spec in host_light_specs(meta, key_gain, rim_gain, volume_factor):
        data = bpy.data.lights.new(spec["name"], "POINT")
        data.energy, data.color = spec["energy"], spec["color"]
        data.volume_factor = spec["volume_factor"]
        data.shadow_soft_size = spec["radius"]
        data.use_shadow = False
        obj = bpy.data.objects.new(spec["name"], data)
        obj.location = spec["location"]
        bpy.context.scene.collection.objects.link(obj)
        obj.light_linking.receiver_collection = _actor_receiver_collection(
            spec["actor_id"], actor_objects[spec["actor_id"]]
        )
