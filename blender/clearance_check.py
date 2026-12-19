"""Camera clearance gate: every camera frame stays >= ``min_clearance_m`` from solid geometry.

Run by ``director.py --qa`` after the render; writes ``qa_clearance.json`` in the receipt
shape ``stage_build --merge-qa`` expects. BVH trees are built once per Blender session from
the evaluated depsgraph, then every frame of the camera timeline is queried.

The filtering and verdict helpers are pure Python so pytest imports them without Blender.
Atmosphere (dust, haze, fog, volumes, particles), cutout actor cards, glass panes and tiny
detail meshes (max bounding-box extent below ``MIN_EXTENT_M``) are not solid set geometry
and are skipped. Pass ``ignore_prefixes`` to skip further objects by name prefix.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

try:
    import bpy  # type: ignore[import-not-found]
    from mathutils.bvhtree import BVHTree  # type: ignore[import-not-found]

    HAS_BPY = True
except ImportError:  # plain Python (pytest, CI lint)
    bpy = None
    BVHTree = None
    HAS_BPY = False

MIN_CLEARANCE_M = 0.45
MIN_EXTENT_M = 0.05
MAX_REPORTED = 50
IGNORE_TOKENS = frozenset(
    {
        "dust", "haze", "fog", "mist", "smoke", "volume", "volumetric", "volumetrics",
        "particle", "particles", "cutout", "cutouts", "card", "cards", "glass", "pane",
        "panes", "dusts", "hazes", "fogs", "mists", "volumes",
    }
)  # fmt: skip
_SPLIT = re.compile(r"[^a-z0-9]+")


def name_tokens(name: str) -> list[str]:
    """Lower-case word tokens of an object name (``DustHaze_01`` -> dust, haze, 01)."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower()
    return [t for t in _SPLIT.split(spaced) if t]


def is_excluded_name(name: str, ignore_prefixes: tuple[str, ...] = ()) -> bool:
    """True for names that are not solid set geometry (default tokens or custom prefixes)."""
    if any(p and name.startswith(p) for p in ignore_prefixes):
        return True
    return any(tok in IGNORE_TOKENS for tok in name_tokens(name))


def is_tiny(dimensions, min_extent_m: float = MIN_EXTENT_M) -> bool:
    """True when the largest bounding-box extent is below ``min_extent_m``."""
    return max(abs(float(d)) for d in dimensions) < min_extent_m


def is_solid(
    name: str,
    dimensions,
    ignore_prefixes: tuple[str, ...] = (),
    min_extent_m: float = MIN_EXTENT_M,
) -> bool:
    """Whether an object belongs in the clearance BVH."""
    return not is_excluded_name(name, ignore_prefixes) and not is_tiny(dimensions, min_extent_m)


def build_receipt(
    frames: list[dict], min_clearance_m: float = MIN_CLEARANCE_M, objects_checked: int = 0
) -> dict:
    """Verdict from per-frame ``{frame, t_s, object, distance_m, cam_pos}`` samples.

    Fails closed: no frames or no solid geometry to measure is a failure, never a pass.
    ``object``/``distance_m`` are ``None`` for a frame with nothing in range.
    """
    reasons: list[str] = []
    if objects_checked < 1:
        reasons.append("no solid geometry to measure clearance against")
    if not frames:
        reasons.append("no camera frames sampled")
    measured = [f for f in frames if f.get("distance_m") is not None]
    violations = [f for f in measured if f["distance_m"] < min_clearance_m]
    worst = min((f["distance_m"] for f in measured), default=None)
    if frames and not measured and objects_checked:
        reasons.append("no frame had solid geometry within query range")
    if violations:
        worst_v = min(violations, key=lambda f: f["distance_m"])
        reasons.append(
            f"{len(violations)} frame(s) closer than {min_clearance_m} m; worst "
            f"{worst_v['distance_m']} m to {worst_v['object']} at frame {worst_v['frame']}"
        )
    return {
        "passed": not reasons,
        "min_clearance_m": min_clearance_m,
        "worst_distance_m": worst,
        "violations": violations[:MAX_REPORTED],
        "violation_count": len(violations),
        "frames_checked": len(frames),
        "objects_checked": objects_checked,
        "reasons": reasons,
    }


def build_trees(depsgraph, ignore_prefixes: tuple[str, ...] = ()) -> list[tuple[str, object]]:
    """One world-space BVH per solid mesh object, from evaluated (modifier-applied) meshes."""
    trees: list[tuple[str, object]] = []
    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type != "MESH" or obj.hide_render or obj.display_type in {"BOUNDS", "WIRE"}:
            continue
        if not is_solid(obj.name, obj.dimensions, ignore_prefixes):
            continue
        mesh = obj.to_mesh()
        try:
            mesh.calc_loop_triangles()
            if not mesh.loop_triangles:
                continue
            world = inst.matrix_world
            verts = [tuple(world @ v.co) for v in mesh.vertices]
            tris = [tuple(t.vertices) for t in mesh.loop_triangles]
            trees.append((obj.name, BVHTree.FromPolygons(verts, tris)))
        finally:
            obj.to_mesh_clear()
    return trees


PARITY_DIRS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_EPS = 1e-4


def parity_inside(count_hits) -> bool:
    """Majority vote of ray-crossing parity along three axes (odd = inside a closed mesh).

    ``count_hits(direction)`` returns how many surface crossings a ray from the point makes.
    Voting across axes keeps a ray that grazes an edge from flipping the verdict.
    """
    odd = sum(1 for d in PARITY_DIRS if count_hits(d) % 2 == 1)
    return odd >= 2


def _crossings(tree, point, direction, limit: int = 256) -> int:
    from mathutils import Vector  # type: ignore[import-not-found]

    origin, vec, n = Vector(point), Vector(direction), 0
    while n < limit:
        hit = tree.ray_cast(origin, vec)
        if hit is None or hit[0] is None:
            break
        n += 1
        origin = hit[0] + vec * _EPS
    return n


def nearest(trees: list[tuple[str, object]], point) -> tuple[str | None, float | None]:
    """``(object_name, distance)`` to the closest solid; ``0.0`` when inside a closed solid.

    A point enclosed by a mesh (camera inside a wall block or crate) has a large unsigned
    distance to that mesh's boundary, so containment is tested by ray parity and reported as
    zero clearance. Open surfaces (planes) are covered by the distance query alone.
    """
    best: tuple[str | None, float | None] = (None, None)
    for name, tree in trees:
        if parity_inside(lambda d, t=tree: _crossings(t, point, d)):
            return name, 0.0
        hit = tree.find_nearest(point)
        if hit is None or hit[0] is None:
            continue
        if best[1] is None or hit[3] < best[1]:
            best = (name, float(hit[3]))
    return best


def sample_frames(frame_start: int, frame_end: int, fps: float, start_s: float = 0.0):
    """``[(frame, t_s)]`` for every frame; ``t_s`` is relative to ``frame_start`` + ``start_s``."""
    return [
        (f, round(start_s + (f - frame_start) / fps, 4)) for f in range(frame_start, frame_end + 1)
    ]


def run(
    out_dir,
    scene=None,
    start_s: float = 0.0,
    frame_start: int | None = None,
    frame_end: int | None = None,
    min_clearance_m: float = MIN_CLEARANCE_M,
    ignore_prefixes: tuple[str, ...] = (),
) -> dict:
    """Check the active camera over every frame; write ``qa_clearance.json``.

    ``frame_start``/``frame_end`` default to the scene range; callers that know the rendered
    range (``director.py --frames``) pass it so the check never depends on render side effects.
    """
    if not HAS_BPY:
        raise RuntimeError("clearance_check.run needs Blender (bpy)")
    scene = scene or bpy.context.scene
    cam = scene.camera
    if cam is None:
        raise RuntimeError("clearance check needs an active scene camera")
    original = scene.frame_current
    f0 = scene.frame_start if frame_start is None else frame_start
    f1 = scene.frame_end if frame_end is None else frame_end
    scene.frame_set(f0)
    trees = build_trees(bpy.context.evaluated_depsgraph_get(), tuple(ignore_prefixes))
    fps = scene.render.fps / (scene.render.fps_base or 1.0)
    frames: list[dict] = []
    try:
        for frame, t_s in sample_frames(f0, f1, fps, start_s):
            scene.frame_set(frame)
            eval_cam = cam.evaluated_get(bpy.context.evaluated_depsgraph_get())
            pos = eval_cam.matrix_world.translation.copy()
            obj_name, dist = nearest(trees, pos)
            frames.append(
                {
                    "frame": frame,
                    "t_s": t_s,
                    "object": obj_name,
                    "distance_m": None if dist is None else round(dist, 4),
                    "cam_pos": [round(c, 4) for c in pos],
                }
            )
    finally:
        scene.frame_set(original)
    receipt = build_receipt(frames, min_clearance_m, len(trees))
    path = Path(out_dir) / "qa_clearance.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Clearance receipt written to {path} (passed={receipt['passed']})")
    return receipt
