"""Named camera-move trajectories (pure Python, no bpy).

``camera_program`` hands this module the move's anchors (start/end setup
camera state) and a normalised ``alpha`` in [0, 1]; it returns the sampled
camera. Kinds: ``orbit``, ``dolly_zoom``, ``path`` (Catmull-Rom), ``rack``
(focus pull) and ``walk`` (seeded handheld spring). ``lerp``/None stays in
``camera_program`` unchanged. Rotations are Blender XYZ Euler degrees; the
camera looks down local -Z, so an aimed camera is ``(90 + pitch, 0, yaw)``.
"""

from __future__ import annotations

import math
import random
import zlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

Vec3 = tuple[float, float, float]
SENSOR_MM = 36.0
MOVE_KINDS = ("lerp", "orbit", "dolly_zoom", "path", "rack", "walk")
TARGETLESS_KINDS = ("rack", "walk")  # kinds that need no aim target
WALK_DEFAULTS = {"amplitude_m": 0.02, "rot_deg": 0.4, "freq_hz": 1.5}
_WALK_DT = 1.0 / 240.0
_WALK_DAMPING = 0.6


@dataclass(frozen=True)
class Anchor:
    """Camera state at one end of a move (explicit station position)."""

    position: Vec3
    rotation: Vec3
    lens_mm: float
    shift: tuple[float, float]
    fstop: float
    focus_m: float


@dataclass(frozen=True)
class MoveSample:
    position: Vec3
    rotation: Vec3
    lens_mm: float
    shift: tuple[float, float]
    focus_m: float | None = None  # set only when the move drives focus


def _lerp(a: float, b: float, alpha: float) -> float:
    return a + (b - a) * alpha


def _lerp3(a: Vec3, b: Vec3, alpha: float) -> Vec3:
    return (_lerp(a[0], b[0], alpha), _lerp(a[1], b[1], alpha), _lerp(a[2], b[2], alpha))


def aim_rotation(position: Vec3, target: Vec3) -> Vec3:
    """Euler degrees (no roll) that point the camera from ``position`` at ``target``."""
    dx, dy, dz = (target[i] - position[i] for i in range(3))
    flat = math.hypot(dx, dy)
    if flat < 1e-9 and abs(dz) < 1e-9:
        return (90.0, 0.0, 0.0)
    pitch = math.degrees(math.atan2(dz, flat))
    yaw = math.degrees(math.atan2(-dx, dy)) if flat >= 1e-9 else 0.0
    return (90.0 + pitch, 0.0, yaw)


def forward_vector(rotation: Vec3) -> Vec3:
    """World-space look direction of a camera with XYZ Euler ``rotation`` (degrees)."""
    rx, ry, rz = (math.radians(r) for r in rotation)
    x, y, z = 0.0, 0.0, -1.0
    y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
    x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
    x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
    return (x, y, z)


def explicit_rotation(position: Vec3, rotation: Vec3) -> Vec3:
    """Stub (all-zero) rotation aims at STUB_LOOKAT; make that explicit."""
    if all(abs(r) < 1e-3 for r in rotation):
        from slate_stage.camera_program import STUB_LOOKAT

        return aim_rotation(position, STUB_LOOKAT)
    return rotation


def _vec(value: Any) -> Vec3:
    return (float(value[0]), float(value[1]), float(value[2]))


def _orbit(start: Anchor, p: dict, alpha: float) -> MoveSample:
    target = _vec(p["target"])
    a0, a1 = float(p["angle_deg_start"]), float(p["angle_deg_end"])
    angle = math.radians(_lerp(a0, a1, alpha))
    height = float(p["height_m"]) if "height_m" in p else start.position[2] - target[2]
    r = float(p["radius_m"])
    pos = (
        target[0] + r * math.cos(angle),
        target[1] + r * math.sin(angle),
        target[2] + height,
    )
    return MoveSample(pos, aim_rotation(pos, target), start.lens_mm, start.shift)


def _dolly_zoom(start: Anchor, p: dict, alpha: float) -> MoveSample:
    """Hold subject width: distance / focal length stays constant (36 mm sensor)."""
    target = _vec(p["target"])
    f0, f1 = float(p["lens_start_mm"]), float(p["lens_end_mm"])
    offset = tuple(start.position[i] - target[i] for i in range(3))
    lens = _lerp(f0, f1, alpha)
    scale = lens / f0  # distance = d0 * f / f0, direction fixed from the target
    pos = (
        target[0] + offset[0] * scale,
        target[1] + offset[1] * scale,
        target[2] + offset[2] * scale,
    )
    return MoveSample(pos, aim_rotation(pos, target), lens, start.shift)


def catmull_rom(points: list[Vec3], u: float) -> Vec3:
    """Uniform Catmull-Rom through ``points`` (ends clamped); u in [0, len-1]."""
    n = len(points)
    u = min(max(u, 0.0), float(n - 1))
    i = min(int(math.floor(u)), n - 2)
    s = u - i
    p0, p1, p2, p3 = points[max(i - 1, 0)], points[i], points[i + 1], points[min(i + 2, n - 1)]
    out = []
    for k in range(3):
        out.append(
            0.5
            * (
                2 * p1[k]
                + (-p0[k] + p2[k]) * s
                + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * s * s
                + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * s**3
            )
        )
    return (out[0], out[1], out[2])


def _path(start: Anchor, p: dict, alpha: float) -> MoveSample:
    pts = [_vec(w) for w in p["waypoints"]]
    u = alpha * (len(pts) - 1)
    pos = catmull_rom(pts, u)
    if "look_at" in p:
        rot = aim_rotation(pos, catmull_rom([_vec(w) for w in p["look_at"]], u))
    elif "target" in p:
        rot = aim_rotation(pos, _vec(p["target"]))
    else:  # follow the tangent, looking slightly ahead of the current point
        ahead = catmull_rom(pts, min(u + 1e-3, len(pts) - 1.0))
        behind = catmull_rom(pts, max(u - 1e-3, 0.0))
        rot = aim_rotation(behind, ahead)
    return MoveSample(pos, rot, start.lens_mm, start.shift)


def _rack(start: Anchor, p: dict, alpha: float) -> MoveSample:
    eased = alpha * alpha * (3.0 - 2.0 * alpha)  # smoothstep
    focus = _lerp(float(p["focus_start_m"]), float(p["focus_end_m"]), eased)
    rot = explicit_rotation(start.position, start.rotation)
    return MoveSample(start.position, rot, start.lens_mm, start.shift, focus)


def walk_seed(move_id: str, params: dict) -> int:
    """Explicit ``seed`` wins; otherwise a stable CRC of the move id."""
    if "seed" in params:
        return int(params["seed"])
    return zlib.crc32(move_id.encode("utf-8"))


@lru_cache(maxsize=64)
def _walk_trace(seed: int, duration: float, freq_hz: float) -> tuple[tuple[float, ...], ...]:
    """Six unit-scale channels (xyz, rot xyz) of a damped spring chasing noise.

    Deterministic: depends only on the arguments. Knots of the driving noise
    sit every ``1/freq_hz`` s; the spring (zeta 0.6, natural frequency
    ``freq_hz``) follows the piecewise-linear target and is clamped to [-1, 1].
    """
    rng = random.Random(seed)
    steps = max(1, int(math.ceil(duration / _WALK_DT)))
    knots = int(math.ceil(duration * freq_hz)) + 2
    drive = [[rng.uniform(-1.0, 1.0) for _ in range(knots)] for _ in range(6)]
    w = 2.0 * math.pi * freq_hz
    pos = [0.0] * 6
    vel = [0.0] * 6
    trace = []
    for step in range(steps + 1):
        t = step * _WALK_DT
        k = min(int(t * freq_hz), knots - 2)
        frac = t * freq_hz - k
        for c in range(6):
            tgt = _lerp(drive[c][k], drive[c][k + 1], frac)
            acc = w * w * (tgt - pos[c]) - 2.0 * _WALK_DAMPING * w * vel[c]
            vel[c] += acc * _WALK_DT
            pos[c] += vel[c] * _WALK_DT
        trace.append(tuple(max(-1.0, min(1.0, v)) for v in pos))
    return tuple(trace)


def _walk_offset(move_id: str, p: dict, duration: float, alpha: float) -> tuple[Vec3, Vec3]:
    cfg = {**WALK_DEFAULTS, **{k: p[k] for k in WALK_DEFAULTS if k in p}}
    trace = _walk_trace(walk_seed(move_id, p), round(duration, 6), float(cfg["freq_hz"]))
    idx = min(int(round(alpha * duration / _WALK_DT)), len(trace) - 1)
    env = math.sin(math.pi * alpha)  # zero at both ends: no pop at the cut in/out
    row = trace[idx]
    amp, rot = float(cfg["amplitude_m"]) * env, float(cfg["rot_deg"]) * env
    return (row[0] * amp, row[1] * amp, row[2] * amp), (row[3] * rot, row[4] * rot, row[5] * rot)


def sample(
    kind: str,
    move_id: str,
    params: dict,
    start: Anchor,
    end: Anchor | None,
    alpha: float,
    duration: float,
) -> MoveSample:
    """Sample a non-lerp move at normalised time ``alpha``.

    The raw trajectory is made continuous with the cameras around it: the
    pose eases from the start setup's pose at ``alpha=0`` into the trajectory
    and, when ``end`` is given, from the trajectory into the end setup's pose
    at ``alpha=1`` (the correction is zero when the params already agree with
    the setups). Lens and shift ease start -> end as well.
    """
    if kind == "walk":
        return _walk(move_id, params, start, end, alpha, duration)
    raw = _raw(kind, start, params, alpha)
    lens, shift = raw.lens_mm, raw.shift
    if end is not None and kind != "dolly_zoom":
        lens = _lerp(start.lens_mm, end.lens_mm, alpha)
        shift = (
            _lerp(start.shift[0], end.shift[0], alpha),
            _lerp(start.shift[1], end.shift[1], alpha),
        )
    raw0, raw1 = _raw(kind, start, params, 0.0), _raw(kind, start, params, 1.0)
    w = alpha * alpha * (3.0 - 2.0 * alpha)
    a0_rot = explicit_rotation(start.position, start.rotation)
    a1_pos, a1_rot = (raw1.position, raw1.rotation)
    if end is not None:
        a1_pos, a1_rot = end.position, explicit_rotation(end.position, end.rotation)
    p, r = [], []
    for i in range(3):
        p.append(
            raw.position[i]
            + (start.position[i] - raw0.position[i]) * (1.0 - w)
            + (a1_pos[i] - raw1.position[i]) * w
        )
        r.append(
            raw.rotation[i]
            + _wrap(a0_rot[i] - raw0.rotation[i]) * (1.0 - w)
            + _wrap(a1_rot[i] - raw1.rotation[i]) * w
        )
    return MoveSample((p[0], p[1], p[2]), (r[0], r[1], r[2]), lens, shift, raw.focus_m)


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _raw(kind: str, start: Anchor, params: dict, alpha: float) -> MoveSample:
    if kind == "orbit":
        return _orbit(start, params, alpha)
    if kind == "dolly_zoom":
        return _dolly_zoom(start, params, alpha)
    if kind == "path":
        return _path(start, params, alpha)
    if kind == "rack":
        return _rack(start, params, alpha)
    raise ValueError(f"unknown camera move kind '{kind}'")


def _walk(
    move_id: str,
    params: dict,
    start: Anchor,
    end: Anchor | None,
    alpha: float,
    duration: float,
) -> MoveSample:
    # Base: hold the start station, or ease to the target station when given.
    end = end or start
    base_pos = _lerp3(start.position, end.position, alpha)
    base_rot = _lerp3(
        explicit_rotation(start.position, start.rotation),
        explicit_rotation(end.position, end.rotation),
        alpha,
    )
    d_pos, d_rot = _walk_offset(move_id, params, duration, alpha)
    pos = (base_pos[0] + d_pos[0], base_pos[1] + d_pos[1], base_pos[2] + d_pos[2])
    rot = (base_rot[0] + d_rot[0], base_rot[1] + d_rot[1], base_rot[2] + d_rot[2])
    shift = (_lerp(start.shift[0], end.shift[0], alpha), _lerp(start.shift[1], end.shift[1], alpha))
    return MoveSample(pos, rot, _lerp(start.lens_mm, end.lens_mm, alpha), shift)


# --- parameter validation (fail closed) -------------------------------------

_SPECS: dict[str, tuple[set[str], set[str]]] = {
    "lerp": (set(), set()),
    "orbit": (
        {"target", "radius_m", "angle_deg_start", "angle_deg_end"},
        {"height_m"},
    ),
    "dolly_zoom": ({"target", "lens_start_mm", "lens_end_mm"}, set()),
    "path": ({"waypoints"}, {"target", "look_at"}),
    "rack": ({"focus_start_m", "focus_end_m"}, set()),
    "walk": (set(), {"amplitude_m", "rot_deg", "freq_hz", "seed"}),
}


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_vec3(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(_num(c) for c in v)


def param_errors(kind: str | None, params: dict | None) -> list[str]:
    """Problems with ``params`` for ``kind`` (empty list = valid)."""
    kind = kind or "lerp"
    params = params or {}
    if kind not in _SPECS:
        return [f"unknown move_kind '{kind}'"]
    required, optional = _SPECS[kind]
    errs = [f"missing param '{k}'" for k in sorted(required - params.keys())]
    errs += [f"unknown param '{k}'" for k in sorted(params.keys() - required - optional)]
    if errs:
        return errs
    for key in ("radius_m", "lens_start_mm", "lens_end_mm", "focus_start_m", "focus_end_m"):
        if key in params and not (_num(params[key]) and params[key] > 0):
            errs.append(f"param '{key}' must be a number > 0")
    for key in ("angle_deg_start", "angle_deg_end", "height_m"):
        if key in params and not _num(params[key]):
            errs.append(f"param '{key}' must be a finite number")
    for key in ("amplitude_m", "rot_deg"):
        if key in params and not (_num(params[key]) and params[key] >= 0):
            errs.append(f"param '{key}' must be a number >= 0")
    if "freq_hz" in params and not (_num(params["freq_hz"]) and params["freq_hz"] > 0):
        errs.append("param 'freq_hz' must be a number > 0")
    seed = params.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        errs.append("param 'seed' must be an integer")
    if "target" in params and not _is_vec3(params["target"]):
        errs.append("param 'target' must be [x, y, z] numbers")
    if kind == "orbit" and not errs and params["angle_deg_start"] == params["angle_deg_end"]:
        errs.append("orbit angle_deg_start and angle_deg_end must differ")
    if kind == "rack" and not errs and params["focus_start_m"] == params["focus_end_m"]:
        errs.append("rack focus_start_m and focus_end_m must differ")
    if kind == "path":
        errs += _path_errors(params)
    return errs


def _path_errors(params: dict) -> list[str]:
    wps = params["waypoints"]
    if not isinstance(wps, (list, tuple)) or len(wps) < 2 or not all(_is_vec3(w) for w in wps):
        return ["param 'waypoints' must be a list of >= 2 [x, y, z] points"]
    errs = []
    length = sum(math.dist(a, b) for a, b in zip(wps, wps[1:], strict=False))
    if length <= 1e-9:
        errs.append("path waypoints have zero length")
    if "look_at" in params:
        look = params["look_at"]
        if not isinstance(look, (list, tuple)) or len(look) != len(wps):
            errs.append("param 'look_at' must have one [x, y, z] point per waypoint")
        elif not all(_is_vec3(w) for w in look):
            errs.append("param 'look_at' must contain [x, y, z] points")
        if "target" in params:
            errs.append("path takes 'target' or 'look_at', not both")
    return errs
