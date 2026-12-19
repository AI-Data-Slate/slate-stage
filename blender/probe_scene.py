"""Read-only scene health probe: writes ``probe.json`` for ``slate_stage.qa.probe_gates``.

Called by ``director.py --qa`` after the render. It only reads scene state, never mutates it.
``bpy`` is imported inside a try/except so the pure helpers import under plain pytest.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
from pathlib import Path

try:
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    HAS_BPY = True
except ImportError:  # plain Python (pytest, CI lint)
    bpy = None
    Vector = None
    HAS_BPY = False

SCHEMA = 1
NONUNIFORM_TOL = 1e-4
_GEOMETRY_TYPES = frozenset({"MESH", "CURVE", "SURFACE", "FONT", "META"})
_FRAME_DIGITS = re.compile(r"\d+(?=\D*$)")


def nonuniform_scale(scale, tol: float = NONUNIFORM_TOL) -> bool:
    """True when the three scale components differ by more than ``tol``."""
    values = [float(v) for v in scale]
    return max(values) - min(values) > tol


def sequence_pattern(path: str) -> str:
    """Glob pattern matching every frame of an image sequence given one frame's path."""
    stem, ext = os.path.splitext(path)
    return _FRAME_DIGITS.sub("*", stem, count=1) + ext


def sequence_resolved(path: str) -> bool:
    """True when at least one file matches the sequence pattern of ``path``."""
    return bool(glob.glob(sequence_pattern(path)))


def world_bounds(points) -> dict | None:
    """Axis-aligned bounds of ``points`` (iterable of xyz); ``None`` when there are none."""
    pts = list(points)
    if not pts:
        return None
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    return {"min": lo, "max": hi}


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _abspath(path: str) -> str:
    return bpy.path.abspath(path) if path.startswith("//") else path


def _images() -> tuple[list[str], list[str]]:
    missing: list[str] = []
    unresolved: list[str] = []
    for img in bpy.data.images:
        if img.source not in {"FILE", "SEQUENCE", "MOVIE"} or img.packed_file:
            continue
        path = _abspath(img.filepath)
        if not path:
            continue
        if img.source == "SEQUENCE":
            if not sequence_resolved(path):
                unresolved.append(img.name)
        elif not os.path.exists(path):
            missing.append(img.name)
    return missing, unresolved


def _libraries() -> list[str]:
    out = []
    for lib in bpy.data.libraries:
        if getattr(lib, "is_missing", False) or not os.path.exists(_abspath(lib.filepath)):
            out.append(lib.name)
    return out


def _bounds_and_counts() -> tuple[dict | None, dict, list[str]]:
    by_type: dict[str, int] = {}
    points: list[tuple[float, float, float]] = []
    skewed: list[str] = []
    for obj in bpy.data.objects:
        by_type[obj.type] = by_type.get(obj.type, 0) + 1
        if nonuniform_scale(obj.scale):
            skewed.append(obj.name)
        if obj.type in _GEOMETRY_TYPES:
            points.extend(tuple(obj.matrix_world @ Vector(c)) for c in obj.bound_box)
    bounds = world_bounds(points)
    if bounds is not None:
        bounds = {k: [_finite_or_none(v) for v in vec] for k, vec in bounds.items()}
    return bounds, by_type, skewed


def _device(strict: bool) -> dict:
    kind = "NONE"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        kind = str(prefs.compute_device_type)
    except (KeyError, AttributeError):
        pass
    return {"type": kind, "engine": bpy.context.scene.render.engine, "strict": strict}


def collect(strict_device: bool = False) -> dict:
    """Snapshot the current Blender scene as a JSON-ready dict (read-only)."""
    scene = bpy.context.scene
    render, view, units = scene.render, scene.view_settings, scene.unit_settings
    missing_images, unresolved = _images()
    bounds, by_type, skewed = _bounds_and_counts()
    return {
        "schema": SCHEMA,
        "blender_version": bpy.app.version_string,
        "render_engine": render.engine,
        "color_management": {"view_transform": view.view_transform, "look": view.look},
        "units": {
            "system": units.system,
            "scale_length": units.scale_length,
            "length_unit": units.length_unit,
        },
        "render": {
            "resolution": [render.resolution_x, render.resolution_y],
            "resolution_percentage": render.resolution_percentage,
            "fps": render.fps,
            "frame_start": scene.frame_start,
            "frame_end": scene.frame_end,
        },
        "device": _device(strict_device),
        "objects": {"total": len(bpy.data.objects), "by_type": by_type},
        "bounds": bounds,
        "missing_images": missing_images,
        "unresolved_sequences": unresolved,
        "missing_libraries": _libraries(),
        "nonuniform_scale_warnings": skewed,
    }


def write_probe(out_dir, strict_device: bool | None = None) -> Path:
    """Write ``<out_dir>/probe.json``; ``SLATE_STRICT_DEVICE=1`` turns on the device gate."""
    if strict_device is None:
        strict_device = os.environ.get("SLATE_STRICT_DEVICE") == "1"
    path = Path(out_dir) / "probe.json"
    path.write_text(json.dumps(collect(strict_device), indent=2) + "\n", encoding="utf-8")
    print(f"Probe written to {path}")
    return path
