"""QA-only observer: where do the Ferrum monocle parts land after a real bake?

Runs inside Blender *after* an unchanged ``director.main()`` and reads evaluated
geometry (hood rim B, iris I, lid D), never a second copy of the rig model.
The pure helpers below work on actor-local vertices and are tested without
``bpy``. Output schema: ``slate-stage/monocle-measure/v1``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA = "slate-stage/monocle-measure/v1"

Vec = tuple[float, float, float]


def uv_to_quad_local(uv: tuple[float, float], corners: list[Vec]) -> Vec:
    """Bilinear map of a card UV (0..1, v up) onto its four local corners.

    ``corners`` are ordered bottom-left, bottom-right, top-right, top-left.
    """
    u, v = uv
    bl, br, tr, tl = corners

    def mix(i: int) -> float:
        return (1 - u) * (1 - v) * bl[i] + u * (1 - v) * br[i] + u * v * tr[i] + (1 - u) * v * tl[i]

    return (mix(0), mix(1), mix(2))


def quad_edge_scales(rest: list[Vec], now: list[Vec]) -> tuple[float, float]:
    """(width, height) scale of an evaluated quad against its rest corners."""

    def length(a: Vec, b: Vec) -> float:
        return math.dist(a, b)

    return (
        length(now[0], now[1]) / length(rest[0], rest[1]),
        length(now[0], now[3]) / length(rest[0], rest[3]),
    )


def root_names(actor: str) -> tuple[str, str]:
    """Rig root object names: Ferrum builds ``{actor}_RIG``, Nine ``{actor}_root``."""
    return f"{actor}_RIG", f"{actor}_root"


def find_root(objects: dict, actor: str):
    for name in root_names(actor):
        if name in objects:
            return objects[name]
    raise KeyError(f"no rig root for {actor!r}: looked for {root_names(actor)}")


def measure_baked_scene(actor: str, rig: dict, aspect: float, frames: list[int]) -> dict:
    """Sample B (rim), I (iris), D (lid) per frame from ``bpy`` evaluated meshes."""
    import bpy  # deferred: QA wrapper only

    if not frames or not all(isinstance(f, int) and f >= 0 for f in frames):
        raise ValueError("frames must be a non-empty list of non-negative ints")
    root = find_root({o.name: o for o in bpy.data.objects}, actor)
    cards = {
        o["slate_card"]: o
        for o in bpy.data.objects
        if o.get("slate_card") and o.parent is not None and _under(o, root)
    }
    mx, my = rig["points"]["monocle"]
    uv = (mx / 100.0, 1.0 - my / 100.0)
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    samples = []
    for frame in frames:
        scene.frame_set(frame)
        row = {"frame": frame}
        for key, name in (("B", "head"), ("I", "monocle_iris"), ("D", "monocle_lid")):
            obj = cards.get(name)
            if obj is None:
                continue
            ev = obj.evaluated_get(depsgraph)
            xs = [ev.matrix_world @ v.co for v in ev.data.vertices]
            if len(xs) != 4:
                raise ValueError(f"card {name!r} has {len(xs)} vertices, expected 4")
            p = uv_to_quad_local(uv, [tuple(c) for c in xs])
            row[key] = [p[0], p[2]]  # card plane is XZ
        samples.append(row)
    return {"schema": SCHEMA, "actor": actor, "frames": samples}


def _under(obj, root) -> bool:
    node = obj
    while node is not None:
        if node == root:
            return True
        node = node.parent
    return False


def write_measure(path: Path, data: dict) -> Path:
    path = Path(path)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return path
