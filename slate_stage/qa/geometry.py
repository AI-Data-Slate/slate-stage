"""Stage geometry shared by blocking view and bbox overlay (pure Python, no bpy).

Mirrors blender/director.py: actors stand on floor-level cards (1 m, z 0..1) at
x=-2 (facing right) or x=+2 (otherwise). The camera follows the same time-based camera program the
director keyframes (beats cut to setups, camera_moves interpolate). Zero
rotation aims at STUB_LOOKAT, with the stub -Y pull-back from the setup station.
"""

from __future__ import annotations

import math
import re

import yaml

from slate_stage.camera_program import STUB_LOOKAT, active_setup, camera_state_at
from slate_stage.qa.gates import Box
from slate_stage.rigs.manifest import load_manifest
from slate_stage.rigs.paths import manifest_path
from slate_stage.schema import Scene

CARD_SIZE = 1.0
SENSOR_MM = 36.0
FOCAL_MM = 50.0
_FRAME_RE = re.compile(r"preview.*?(\d+)\.png$")


def actor_x(facing: str) -> float:
    return -2.0 if facing == "right" else 2.0


def camera_pose(
    scene: Scene, t: float = 0.0
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return (position, rotation_deg) from the same program the director uses."""
    state = camera_state_at(scene, t)
    return state.position, state.rotation


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _norm(a):
    n = math.sqrt(_dot(a, a)) or 1.0
    return (a[0] / n, a[1] / n, a[2] / n)


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def camera_basis(pos, rot_deg):
    """(right, up, forward) unit vectors. Zero rotation -> look at STUB_LOOKAT."""
    if all(abs(r) < 1e-3 for r in rot_deg):
        fwd = _norm(_sub(STUB_LOOKAT, pos))
        right = _norm(_cross(fwd, (0.0, 0.0, 1.0)))
        return right, _cross(right, fwd), fwd
    rx, ry, rz = (math.radians(r) for r in rot_deg)
    cx, sx, cy, sy = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # Blender XYZ euler: R = Rz * Ry * Rx; columns are local axes in world space.
    m = [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
    col = lambda j: (m[0][j], m[1][j], m[2][j])  # noqa: E731
    fwd = tuple(-v for v in col(2))
    return col(0), col(1), fwd


def hfov_deg(lens_mm: float = FOCAL_MM) -> float:
    return math.degrees(2 * math.atan(SENSOR_MM / (2 * lens_mm)))


def project(
    point,
    pos,
    basis,
    width: int,
    height: int,
    lens_mm: float = FOCAL_MM,
    shift: tuple[float, float] = (0.0, 0.0),
):
    """Project a world point to pixels; None if behind camera.

    ``shift`` is Blender's lens shift in units of the frame width: positive x
    moves the view window right (the image left), positive y up.
    """
    right, up, fwd = basis
    d = _sub(point, pos)
    z = _dot(d, fwd)
    if z <= 1e-6:
        return None
    f = lens_mm / SENSOR_MM * width  # focal length in pixels (sensor fit: width)
    return (
        width / 2 + f * _dot(d, right) / z - shift[0] * width,
        height / 2 - f * _dot(d, up) / z + shift[1] * width,
    )


def _mark_corners(a, mark, manifests) -> list[tuple[float, float, float]]:
    """World corners of one actor's card at its ``cast_marks`` placement.

    The card is the rig's cut-out (``manifest.height_m * mark.scale`` tall, aspect from the
    variant PNG) anchored so that ``variant.origin_pct`` lands on ``mark.position``. Without
    a manifest file the card is a ``CARD_SIZE * mark.scale`` square anchored at (50, 100).
    """
    px, py, pz = mark.position
    manifest = (manifests or {}).get(a.rig_ref)
    if manifest is None:
        path = manifest_path(a.rig_ref)
        try:
            manifest = load_manifest(path) if path.is_file() else None
        except (OSError, ValueError, yaml.YAMLError):
            manifest = None
    if manifest is None:
        h_m = w_m = CARD_SIZE * mark.scale
        ox, oy = 50.0, 100.0
    else:
        v_name = mark.rig_variant or a.rig_variant
        if v_name and v_name in manifest.variants:
            variant = manifest.variants[v_name]
        else:
            variant = next(iter(manifest.variants.values()), None)
        target_png = variant.png if variant else manifest.files[0].path
        ox, oy = variant.origin_pct if variant else (50.0, 100.0)
        src = next((f for f in manifest.files if f.path == target_png), None)
        aspect = (src.width / src.height) if (src and src.width and src.height) else 1.0
        h_m = manifest.height_m * mark.scale
        w_m = h_m * aspect
    x0, x1 = px - (ox / 100.0) * w_m, px + (1.0 - ox / 100.0) * w_m
    z0, z1 = pz + (oy / 100.0 - 1.0) * h_m, pz + (oy / 100.0) * h_m
    return [(x0, py, z0), (x1, py, z0), (x0, py, z1), (x1, py, z1)]


def actor_boxes(
    scene: Scene, width: int, height: int, t: float = 0.0, manifests=None
) -> list[Box]:
    """Screen-space bounding boxes of each actor's card at time t.

    An actor with a ``cast_marks`` entry in the setup active at ``t`` is projected from its
    mark and rig manifest (``manifests``: optional ``rig_ref -> RigManifest`` overrides);
    every other actor keeps the placeholder floor card at ``actor_x(facing)``.
    """
    state = camera_state_at(scene, t)
    pos, basis_rot = state.position, state.rotation
    basis = camera_basis(pos, basis_rot)
    setup = active_setup(scene, t)
    marks = setup.cast_marks if setup is not None else {}
    h = CARD_SIZE / 2
    boxes = []
    for a in scene.cast:
        if a.id in marks:
            corners = _mark_corners(a, marks[a.id], manifests)
        else:
            x = actor_x(a.facing)
            corners = [
                (x + dx, 0.0, dz)
                for dx in (-h, h)
                for dz in (0.0, CARD_SIZE)  # card stands on the floor
            ]
        pts = [
            project(c, pos, basis, width, height, state.lens_mm, state.shift) for c in corners
        ]
        pts = [p for p in pts if p is not None]
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        boxes.append(Box(min(xs), min(ys), max(xs), max(ys), a.id))
    return boxes
