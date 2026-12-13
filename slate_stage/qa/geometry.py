"""Stage geometry shared by blocking view and bbox overlay (pure Python, no bpy).

Mirrors blender/director.py: actors stand on floor-level cards (1 m, z 0..1) at
x=-2 (facing right) or x=+2 (otherwise). The camera follows the same time-based camera program the
director keyframes (beats cut to setups, camera_moves interpolate). Zero
rotation aims at STUB_LOOKAT, with the stub -Y pull-back from the setup station.
"""

from __future__ import annotations

import math
import re

from slate_stage.camera_program import STUB_LOOKAT, camera_state_at
from slate_stage.qa.gates import Box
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


def actor_boxes(
    scene: Scene, width: int, height: int, t: float = 0.0
) -> list[Box]:
    """Screen-space bounding boxes of each actor's placeholder card at time t."""
    state = camera_state_at(scene, t)
    pos, basis_rot = state.position, state.rotation
    basis = camera_basis(pos, basis_rot)
    h = CARD_SIZE / 2
    boxes = []
    for a in scene.cast:
        x = actor_x(a.facing)
        pts = [
            project(
                (x + dx, 0.0, dz), pos, basis, width, height, state.lens_mm, state.shift
            )
            for dx in (-h, h)
            for dz in (0.0, CARD_SIZE)  # card stands on the floor
        ]
        pts = [p for p in pts if p is not None]
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        boxes.append(Box(min(xs), min(ys), max(xs), max(ys), a.id))
    return boxes
