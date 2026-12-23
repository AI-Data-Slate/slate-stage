"""Nine's parchment: a 9 x 33 position-based cloth hung from the cranial socket (scroll-v7).

Pure Python port of the private ``kit7/sheet.cpp`` solver (no numpy, no compiler, no bpy), so the
Blender bake, the pytest suite and the clearance gate all run the *same* deterministic surface.
Units: 1.0 = 1,000 paint pixels, +Y down, +Z toward the nose (the scroll-v7 ``scroll_sim`` frame).

Only the upper bridge row is pinned (a rigid crossbar moved by the skull transform); the rest,
including the torn tip, is free. Speech never drives the sheet: the carrier is built from the skull
tilt and hover channels only. ``solve`` pre-rolls 90 frames from the frame-0 pose, so a shot starts
settled, never from a cut.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from . import nine_watch_layout as wl

COLS, ROWS = 9, 33
LENGTH = 1.139  # units: 1,139 px = the 999-px sheet + 140 px leader running up into the skull
WIDTH = 0.284
LEADER_PX = 140  # painted paper.png has no leader; the top row is replicated 140 px upwards
PARAMS = {"draft": 1.0, "drag": 2.85, "bend": 0.295, "gravity": 23.0}
SUBSTEPS = 5
ITERATIONS = 5
PREROLL = 90
FPS = 30.0
COSINE = math.sqrt(1.0 - 0.25)  # counter-view yaw 30 deg: lateral axis foreshortened
SIGN = -0.5  # LINK counter-view: depth toward the nose runs toward the viewer's left

__all__ = [
    "COLS",
    "ROWS",
    "carrier",
    "project",
    "solve",
    "texture_rows",
]


# --------------------------------------------------------------------------- carrier


def socket_px(tilt_deg: float, hover_px: float) -> tuple[float, float]:
    """Cranial socket relative to the skull anchor (paint px, y down): view roll, tilt, lift."""
    roll = math.radians(wl.VIEW_DEGREES + tilt_deg)
    c, s = math.cos(roll), math.sin(roll)
    sx, sy = wl.PAPER_SOCKET
    return c * sx - s * sy, s * sx + c * sy - hover_px


def local_surface(
    points: Sequence[tuple[float, float, float]],
    drive_xyz: tuple[float, float, float],
    tilt_deg: float,
    hover_px: float,
    pin0: tuple[float, float],
) -> list[tuple[float, float]]:
    """The frame's surface in the *root-local* paint frame (anchor at 0,0, y down).

    The cloth lives in the room: gravity never rotates with the head. The Blender sheet is parented
    to the rolling, lifting root, so the room-frame points are carried back through the root
    transform (undo the lift, then the tilt about the anchor).
    """
    pin = (pin0[0] + 1000.0 * drive_xyz[0], pin0[1] + 1000.0 * drive_xyz[1])
    a = math.radians(-tilt_deg)
    c, s = math.cos(a), math.sin(a)
    out = []
    for x, y in project(points, pin, drive_xyz):
        y += hover_px
        out.append((c * x - s * y, s * x + c * y))
    return out


def carrier(
    tilt_deg: Sequence[float], hover_px: Sequence[float]
) -> list[tuple[float, float, float, float]]:
    """Per-frame ``(x, y, z, roll)`` of the cranial socket, from the skull channels only.

    ``tilt_deg`` is the skull roll (image sense, + clockwise) and ``hover_px`` the lift in paint
    pixels (+ up), both in the shared paint frame of ``nine_watch_layout``. The socket sits on the
    skull midline, so it only rides the rigid head: rotated about the anchor by the whole view roll
    plus the tilt, then lifted. ``x, y`` are relative to frame 0 (1,000 px per unit).
    """
    if len(tilt_deg) != len(hover_px) or not len(tilt_deg):
        raise ValueError("Invalid skull carrier")
    out = []
    first = None
    for tilt, hover in zip(tilt_deg, hover_px, strict=True):
        if not (math.isfinite(tilt) and math.isfinite(hover)):
            raise ValueError("Unusable IX root")
        roll = math.radians(wl.VIEW_DEGREES + tilt)
        x, y = socket_px(tilt, hover)
        if first is None:
            first = (x, y)
        out.append(
            ((x - first[0]) / 1000.0, (y - first[1]) / 1000.0, wl.PAPER_SOCKET_HEAD[2], roll)
        )
    return out


def rest_surface() -> list[tuple[float, float]]:
    """Root-local ``(x, z)`` metres of the mesh Blender draws at rest (anchor at 0,0, z up).

    The sheet settled (pre-rolled) on a level, still skull - a real hanging sheet even when no
    bake runs (a keyless hold).
    """
    level = carrier([0.0], [0.0])
    local = local_surface(solve(level)[0], level[0][:3], 0.0, 0.0, socket_px(0.0, 0.0))
    return [(x * wl.MPP, -y * wl.MPP) for x, y in local]


# --------------------------------------------------------------------------- wind field


def _field(i: int, seed: int) -> float:
    a = (i * 2654435761 + seed) & 0xFFFFFFFF
    a ^= a >> 16
    a = (a * 0x7FEB352D) & 0xFFFFFFFF
    a ^= a >> 15
    a = (a * 0x846CA68B) & 0xFFFFFFFF
    a ^= a >> 16
    return a * (2.0 / 4294967295.0) - 1.0


def _wind(t: float, seed: int) -> float:
    i = math.floor(t)
    f = t - i
    f = f * f * f * (10.0 + f * (6.0 * f - 15.0))
    return _field(i, seed) * (1.0 - f) + _field(i + 1, seed) * f


# --------------------------------------------------------------------------- solver


def _build_constraints(dx: float, dy: float, bend: float):
    n = COLS

    def weight(i: int) -> float:
        return 0.0 if i < n else 1.0

    edges: list[tuple[int, int, float, float]] = []
    bends: list[tuple[int, int, int, float]] = []

    def link(i: int, j: int, length: float, k: float) -> None:
        edges.append((i, j, length, k / (weight(i) + weight(j))))

    diag = math.hypot(dx, dy)
    for r in range(1, ROWS):
        for j in range(COLS):
            i = r * n + j
            link(i, i - n, dy, 0.997)
            if j:
                link(i, i - 1, dx, 0.99)
                link(i, i - n - 1, diag, 0.82)
            if j + 1 < COLS:
                link(i, i - n + 1, diag, 0.82)
            if r >= 4:
                link(i, i - 4 * n, 4 * dy, 0.22)
            if r >= 2:
                bends.append((i, i - n, i - 2 * n, bend / (5.0 + weight(i - 2 * n))))
            if j >= 2:
                bends.append((i, i - 1, i - 2, bend * 0.78 / 6.0))
    return edges, bends


def solve(
    drive: Sequence[Sequence[float]],
    *,
    draft: float = PARAMS["draft"],
    drag: float = PARAMS["drag"],
    bend: float = PARAMS["bend"],
    gravity: float = PARAMS["gravity"],
    fps: float = FPS,
) -> list[list[tuple[float, float, float]]]:
    """Surface points per frame: ``frames`` lists of ``ROWS * COLS`` ``(x, y, z)`` (row-major)."""
    frames = len(drive)
    if frames < 1 or any(len(d) != 4 or not all(math.isfinite(v) for v in d) for d in drive):
        raise ValueError("Invalid skull carrier")
    n = COLS * ROWS
    dx, dy = WIDTH / (COLS - 1), LENGTH / (ROWS - 1)
    edges, bends = _build_constraints(dx, dy, bend)
    x0, y0, z0, a0 = drive[0]
    px, py, pz = [0.0] * n, [0.0] * n, [0.0] * n
    for r in range(ROWS):
        for j in range(COLS):
            i = r * COLS + j
            u = (j - 4) * dx
            px[i], py[i], pz[i] = x0 + u * math.cos(a0), y0 + u * math.sin(a0) + r * dy, z0
    qx, qy, qz = px[:], py[:], pz[:]  # previous positions
    dt = 1.0 / (fps * SUBSTEPS)
    damp = math.exp(-drag * dt)
    dt2 = dt * dt
    tension = [(r, j, dy * r * 1.003) for r in range(1, ROWS) for j in range(COLS)]
    out: list[list[tuple[float, float, float]]] = []
    for f in range(-PREROLL, frames):
        nxt = drive[max(0, f)]
        last = drive[max(0, f - 1)]
        for s in range(1, SUBSTEPS + 1):
            k = s / SUBSTEPS
            t = (f - 1 + k) / fps
            mx = last[0] + k * (nxt[0] - last[0])
            my = last[1] + k * (nxt[1] - last[1])
            mz = last[2] + k * (nxt[2] - last[2])
            a = last[3] + k * (nxt[3] - last[3])
            cx, cy = math.cos(a), math.sin(a)
            for j in range(COLS):
                px[j], py[j], pz[j] = mx + cx * (j - 4) * dx, my + cy * (j - 4) * dx, mz
            for r in range(1, ROWS):
                v = r * dy / LENGTH
                y = r * dy
                wa = _wind(t * 1.23 + 0.57 * y, 139)
                wb = _wind(t * 2.21 + y * 1.78, 478)
                wc = _wind(t * 3.1 + y * 2.9, 847)
                we = _wind(t * 0.71 + 0.23 * y, 7199)
                pressure = (wa * 2.02 + wb * 1.36 + wc * 0.68 + we * 1.24) * (0.43 + 0.88 * v)
                row = r * COLS
                tx, ty, tz = (
                    px[row + COLS - 1] - px[row],
                    py[row + COLS - 1] - py[row],
                    pz[row + COLS - 1] - pz[row],
                )
                ux, uy, uz = (
                    px[row + 4] - px[row + 4 - COLS],
                    py[row + 4] - py[row + 4 - COLS],
                    pz[row + 4] - pz[row + 4 - COLS],
                )
                nx, ny, nz = ty * uz - tz * uy, tz * ux - tx * uz, tx * uy - ty * ux
                inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz + 1e-23)
                nx, ny, nz = nx * inv, ny * inv, nz * inv
                side = 0.74 * wb - 0.42 * wa + 0.36 * wc
                ax_base = (0.62 * we + 0.41 * wb - 0.3 * wc) * draft
                for j in range(COLS):
                    i = row + j
                    u = (j - 4) * 0.25
                    lift = pressure + u * side + 0.35 * (u * u - 0.33) * we
                    lf = draft * lift
                    ox, oy, oz = px[i], py[i], pz[i]
                    px[i] = ox + (ox - qx[i]) * damp + (ax_base + nx * lf) * dt2
                    py[i] = oy + (oy - qy[i]) * damp + (gravity + ny * lf) * dt2
                    pz[i] = oz + (oz - qz[i]) * damp + (nz * lf) * dt2
                    qx[i], qy[i], qz[i] = ox, oy, oz
            for sweep in range(ITERATIONS):
                for a_i, b_i, c_i, kk in bends:
                    dfx = (px[a_i] + px[c_i] - 2.0 * px[b_i]) * kk
                    dfy = (py[a_i] + py[c_i] - 2.0 * py[b_i]) * kk
                    dfz = (pz[a_i] + pz[c_i] - 2.0 * pz[b_i]) * kk
                    px[a_i] -= dfx
                    py[a_i] -= dfy
                    pz[a_i] -= dfz
                    px[b_i] += 2.0 * dfx
                    py[b_i] += 2.0 * dfy
                    pz[b_i] += 2.0 * dfz
                    if c_i >= COLS:
                        px[c_i] -= dfx
                        py[c_i] -= dfy
                        pz[c_i] -= dfz
                order = reversed(edges) if (sweep + s) % 2 else edges
                for a_i, b_i, rest, kk in order:
                    ddx, ddy, ddz = px[b_i] - px[a_i], py[b_i] - py[a_i], pz[b_i] - pz[a_i]
                    m = math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz + 1e-23)
                    fac = (1.0 - rest / m) * kk
                    ddx, ddy, ddz = ddx * fac, ddy * fac, ddz * fac
                    px[a_i] += ddx
                    py[a_i] += ddy
                    pz[a_i] += ddz
                    if b_i >= COLS:
                        px[b_i] -= ddx
                        py[b_i] -= ddy
                        pz[b_i] -= ddz
                for r, j, limit in tension:
                    i, top = r * COLS + j, j
                    ex, ey, ez = px[i] - px[top], py[i] - py[top], pz[i] - pz[top]
                    length = math.sqrt(ex * ex + ey * ey + ez * ez + 1e-23)
                    if length > limit:
                        sc = limit / length
                        px[i], py[i], pz[i] = (
                            px[top] + ex * sc,
                            py[top] + ey * sc,
                            pz[top] + ez * sc,
                        )
        if f >= 0:
            out.append(list(zip(px, py, pz, strict=True)))
    return out


# --------------------------------------------------------------------------- projection


def project(
    points: Sequence[tuple[float, float, float]], pin: tuple[float, float], drive_xyz
) -> list[tuple[float, float]]:
    """Paint-pixel positions of a frame's surface in the LINK counter-view.

    ``pin`` is the socket's paint-frame position (px) and ``drive_xyz`` the frame's carrier
    ``(x, y, z)``: the surface is offset from the moving pin, gravity never rotating with the head
    (scroll-v7 ``Parchment.project``).
    """
    ox, oy, oz = drive_xyz
    return [
        (
            pin[0] + 1000.0 * ((x - ox) * COSINE + (z - oz) * SIGN),
            pin[1] + 1000.0 * (y - oy),
        )
        for x, y, z in points
    ]


def texture_rows() -> list[float]:
    """UV v (0 = top of ``paper.png``) of each mesh row: the 140-px leader samples the top row."""
    paper = LENGTH * 1000.0 - LEADER_PX
    return [max(0.0, (r * LENGTH * 1000.0 / (ROWS - 1) - LEADER_PX) / paper) for r in range(ROWS)]
