"""Mechanicus view screen geometry, camera presets and mesh data (pure Python, no ``bpy``).

One procedural 3D brass-and-gunmetal cogitator screen serves every view screen: the
``reliquary`` hero display and the ``compact`` secondary/exhibit monitor. Every number the
Blender builder (``blender/sets/mechanicus_screen.py``) and the tests need is derived here, so
the geometry invariants are checkable without Blender.

Axes follow the other sets: the screen faces -Y, X is right, Z is up, metres.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

VARIANTS: tuple[str, ...] = ("reliquary", "compact")
DEFAULT_SCREEN_SIZES: dict[str, tuple[float, float]] = {
    "reliquary": (1.60, 1.20),
    "compact": (1.08, 0.81),
}
DEFAULT_DESK_Z = -1.06
# ``screen_w`` of the reference reliquary screen: every detail scales by ``screen_w / 1.60``.
REFERENCE_SCREEN_W = 1.60
SET_REF_VARIANTS: dict[str, str] = {
    "mechanicus_screen_v1": "reliquary",
    "mechanicus_screen_compact_v1": "compact",
}

# Per-variant armor / bezel constants, in metres at ``scale == 1`` (screen_w == 1.60).
_ARMOR: dict[str, dict[str, float]] = {
    "reliquary": {"side_wing": 0.37, "top_border": 0.25, "chamfer": 0.24, "depth": 0.48},
    "compact": {"side_wing": 0.16, "top_border": 0.16, "chamfer": 0.14, "depth": 0.30},
}
_BEZEL_MARGIN: dict[str, float] = {"reliquary": 0.148, "compact": 0.125}
_BEZEL_CHAMFER = 0.155
# Outer front chamfer of the brass bezel (``blender/sets/mechanicus_screen.py`` ``bezel_profiles``,
# x ``scale``): the flange ring steps in by ``BEZEL_EDGE_STEP`` from ``BEZEL_FLANGE_Y`` to
# ``BEZEL_FRONT_Y``. Its right-hand face is the rim rail ``qa.look_parity`` measures.
BEZEL_EDGE_STEP = 0.024
BEZEL_FLANGE_Y = -0.044
BEZEL_FRONT_Y = -0.065
# Reliquary extras that stand outside the armor box: tube racks, crest, lower console.
_RACK_REACH = 0.105 + 0.10
_CREST_RISE = 0.148 + 0.072
_CONSOLE_DROP = 0.52


@dataclass(frozen=True)
class ScreenDimensions:
    """Outer envelope of one screen; ``*_out`` are the gunmetal armor half-extents."""

    variant: str
    screen_w: float
    screen_h: float
    scale: float
    hw: float
    hh: float
    hw_out: float
    hh_out: float
    ch_out: float
    depth_housing: float
    bezel_hw: float
    bezel_hh: float
    bezel_chamfer: float
    total_width: float
    total_height: float


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(
            f"unknown mechanicus screen variant {variant!r}; expected one of {VARIANTS}"
        )


def variant_for_set_ref(set_ref: str) -> str:
    """Variant of a registered ``set_ref``; fails closed on any other name."""
    try:
        return SET_REF_VARIANTS[set_ref]
    except KeyError:
        raise ValueError(
            f"set_ref {set_ref!r} is not a mechanicus screen set; expected one of "
            f"{tuple(SET_REF_VARIANTS)}"
        ) from None


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return float(value)


def screen_dimensions(
    variant: str, screen_w: float | None = None, screen_h: float | None = None
) -> ScreenDimensions:
    """Armor, bezel and bounding-box extents for ``variant`` (defaults per variant)."""
    _check_variant(variant)
    default_w, default_h = DEFAULT_SCREEN_SIZES[variant]
    w = _positive("screen_w", default_w if screen_w is None else screen_w)
    h = _positive("screen_h", default_h if screen_h is None else screen_h)
    scale = w / REFERENCE_SCREEN_W
    hw, hh = w / 2.0, h / 2.0
    armor = _ARMOR[variant]
    hw_out = hw + armor["side_wing"] * scale
    hh_out = hh + armor["top_border"] * scale
    margin = _BEZEL_MARGIN[variant] * scale
    full = variant == "reliquary"
    half_total_w = hw_out + (_RACK_REACH * scale if full else 0.0)
    top = max(hh_out, hh + _CREST_RISE * scale) if full else hh_out
    bottom = hh_out + _CONSOLE_DROP * scale if full else hh_out
    return ScreenDimensions(
        variant=variant,
        screen_w=w,
        screen_h=h,
        scale=scale,
        hw=hw,
        hh=hh,
        hw_out=hw_out,
        hh_out=hh_out,
        ch_out=armor["chamfer"] * scale,
        depth_housing=armor["depth"] * scale,
        bezel_hw=hw + margin,
        bezel_hh=hh + margin,
        bezel_chamfer=_BEZEL_CHAMFER * scale,
        total_width=2.0 * half_total_w,
        total_height=top + bottom,
    )


# ---------------------------------------------------------------------------
# Camera presets (framing of the approved renders)
# ---------------------------------------------------------------------------

SENSOR_MM = 36.0
# The dialogue framing gets this much extra vertical headroom so the lower console is not clipped.
DIALOGUE_HEADROOM = 1.04

CAMERA_PRESETS: dict[str, dict] = {
    "front": {"position": (0.0, -5.70, 0.02), "target": (0.0, 0.0, 0.02), "lens_mm": 45.0},
    "three_quarter": {
        "position": (-2.60, -5.25, 0.34),
        "target": (0.02, 0.04, -0.02),
        "lens_mm": 44.0,
    },
    "dialogue": {
        "position": (0.0, -5.05, 0.05),
        "target": (0.0, 0.0, 0.04),
        "lens_mm": 48.0 / DIALOGUE_HEADROOM,
    },
    "dual": {"position": (0.05, -6.30, 0.10), "target": (0.05, 0.0, -0.02), "lens_mm": 42.0},
    # Manifest camera presets: the whole housing + shrine (exhibit/delay), a tight glass shot
    # and an off-axis mid shot, so no window ever needs the flat reliquary bezel.
    "wide": {"position": (0.0, -7.80, 0.10), "target": (0.0, 0.0, -0.02), "lens_mm": 40.0},
    "close": {"position": (0.0, -3.30, 0.02), "target": (0.0, 0.0, 0.02), "lens_mm": 50.0},
    "gap": {"position": (0.90, -4.60, 0.05), "target": (0.0, 0.0, 0.0), "lens_mm": 50.0},
    # Phone-readable standalone feed: the 4:3 CRT glass (1.60 m) spans 1.60 / (2.70 * 36/45)
    # = 74.1 % of a 16:9 frame (2.70 m * 36/45 = 2.16 m wide), the whole glass height in frame.
    "feed": {"position": (0.0, -2.70, 0.02), "target": (0.0, 0.0, 0.02), "lens_mm": 45.0},
}
# Default preset of each manifest camera when its window is served by a mechanicus screen.
CAMERA_PRESET_FOR_CAM: dict[str, str] = {
    "cog_feed": "feed",
    "cog_wide": "wide",
    "cog_close": "close",
    "cog_gap": "gap",
}

_SEQ_RE = re.compile(r"_\d{4}\.png$", re.IGNORECASE)


def sequence_settings(
    png_name: str,
    frame_count: int = 1,
    fps: int = 24,
    start_s: float = 0.0,
    force: bool = False,
) -> dict | None:
    """Blender image-sequence settings for an animated glass, ``None`` for a still.

    Mirrors ``crt_glass.py``: sequences are 1-indexed (``<prefix>_0001.png`` at t=0 s), so the
    first shown frame is ``1 + round(start_s * fps)`` via ``frame_offset``.
    """
    count = max(1, int(frame_count))
    if not (force or (count > 1 and _SEQ_RE.search(png_name))):
        return None
    return {
        "frame_duration": count,
        "frame_start": 1,
        "frame_offset": int(round(float(start_s) * max(1, int(fps)))),
        "use_auto_refresh": True,
    }


_AIM_EPS = 1e-9  # below this a camera aim has no direction / no defined horizon


def camera_rotation_deg(
    position: tuple[float, float, float], target: tuple[float, float, float]
) -> tuple[float, float, float]:
    """XYZ Euler degrees of a camera at ``position`` aimed at ``target`` with a level horizon.

    Matches ``Vector.to_track_quat("-Z", "Y").to_euler("XYZ")`` in ``blender/camera_rig.py``
    without Blender: a level aim along +Y is ``(90, 0, 0)``; elevation adds to X, and a
    sideways aim turns about Z. Fails closed when the two points coincide.
    """
    dx, dy, dz = (float(t) - float(p) for p, t in zip(position, target, strict=True))
    horizontal = math.hypot(dx, dy)
    if math.hypot(horizontal, dz) < _AIM_EPS:
        raise ValueError("camera position and target coincide")
    if horizontal < _AIM_EPS:
        raise ValueError("camera aimed straight up or down has no defined horizon")
    pitch = 90.0 + math.degrees(math.atan2(dz, horizontal))
    yaw = -math.degrees(math.atan2(dx, dy))
    return (round(pitch, 9) + 0.0, 0.0, round(yaw, 9) + 0.0)


def camera_for(preset: str) -> dict:
    """``{preset, position, target, rotation, lens_mm, sensor_mm}`` for a preset; fails closed."""
    try:
        spec = CAMERA_PRESETS[preset]
    except KeyError:
        raise ValueError(
            f"unknown camera preset {preset!r}; expected one of {tuple(CAMERA_PRESETS)}"
        ) from None
    position, target = tuple(spec["position"]), tuple(spec["target"])
    return {
        "preset": preset,
        "position": position,
        "target": target,
        "rotation": camera_rotation_deg(position, target),
        "lens_mm": spec["lens_mm"],
        "sensor_mm": SENSOR_MM,
    }


# CRT phosphor rim: the dome rim sits ``CRT_RIM_Y`` (x scale) behind the screen origin and the
# phosphor is ``CRT_OVERSIZE`` (x scale) larger than ``screen_w`` / ``screen_h`` (see
# ``blender/sets/mechanicus_screen.py``: ``y_base=0.048 * scale``, ``screen_w + 0.012 * scale``).
CRT_RIM_Y = 0.048
CRT_OVERSIZE = 0.012


def crt_rect_in_camera(
    camera_id: str,
    size: tuple[int, int] = (1920, 1080),
    *,
    variant: str = "reliquary",
    preset: str | None = None,
) -> tuple[int, int, int, int]:
    """Bounding box (camera-frame px) of the CRT rim of a standalone mechanicus screen.

    Pinhole projection of the four CRT rim corners through the active camera preset
    (``preset`` or ``CAMERA_PRESET_FOR_CAM[camera_id]``): horizontal sensor fit, ``size`` px wide.
    The screen sits at the world origin facing -Y with default dimensions of ``variant``.
    May extend outside ``size``; fails closed when the rim is behind the camera.
    """
    cam = camera_for(preset or CAMERA_PRESET_FOR_CAM[camera_id])
    dims = screen_dimensions(variant)
    px, py, pz = cam["position"]
    tx, ty, tz = cam["target"]
    fwd = (tx - px, ty - py, tz - pz)
    norm = math.sqrt(sum(c * c for c in fwd))
    fwd = tuple(c / norm for c in fwd)
    rx, ry_ = fwd[1], -fwd[0]  # fwd x +Z
    rnorm = math.hypot(rx, ry_)
    right = (rx / rnorm, ry_ / rnorm, 0.0)
    up = (
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    )
    focal_px = cam["lens_mm"] / cam["sensor_mm"] * size[0]
    hw = (dims.screen_w + CRT_OVERSIZE * dims.scale) / 2.0
    hh = (dims.screen_h + CRT_OVERSIZE * dims.scale) / 2.0
    rim_y = CRT_RIM_Y * dims.scale
    xs: list[float] = []
    ys: list[float] = []
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            v = (sx * hw - px, rim_y - py, sz * hh - pz)
            depth = sum(a * b for a, b in zip(v, fwd, strict=True))
            if depth <= 1e-6:
                raise ValueError(f"CRT rim is behind camera preset {cam['preset']!r}")
            u = sum(a * b for a, b in zip(v, right, strict=True))
            w = sum(a * b for a, b in zip(v, up, strict=True))
            xs.append(size[0] / 2.0 + focal_px * u / depth)
            ys.append(size[1] / 2.0 - focal_px * w / depth)
    return (round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys)))


# ---------------------------------------------------------------------------
# Mesh data helpers
# ---------------------------------------------------------------------------


def chamfer_rect_ring(
    hw: float,
    hh: float,
    chamfer: float,
    y: float,
    corner_segs: int = 4,
    rounded: bool = False,
) -> list[tuple[float, float, float]]:
    """Closed ring of ``4 * (corner_segs + 1)`` points in the XZ plane at depth ``y``.

    ``rounded=False`` cuts the corners flat (octagon-like); ``rounded=True`` rounds them with a
    quarter arc. The chamfer is clamped to 45% of the half extents so the ring never folds.
    """
    if hw <= 0 or hh <= 0:
        raise ValueError(f"ring half extents must be positive, got hw={hw!r} hh={hh!r}")
    if corner_segs < 1:
        raise ValueError(f"corner_segs must be >= 1, got {corner_segs!r}")
    c = min(chamfer, hw * 0.45, hh * 0.45)
    pts: list[tuple[float, float, float]] = []
    if not rounded:
        corners = [
            ((hw - c, -hh), (hw, -hh + c)),
            ((hw, hh - c), (hw - c, hh)),
            ((-hw + c, hh), (-hw, hh - c)),
            ((-hw, -hh + c), (-hw + c, -hh)),
        ]
        for (x0, z0), (x1, z1) in corners:
            for k in range(corner_segs + 1):
                t = k / corner_segs
                pts.append((x0 + (x1 - x0) * t, y, z0 + (z1 - z0) * t))
        return pts
    arcs = [
        (hw - c, -hh + c, -math.pi / 2, 0.0),
        (hw - c, hh - c, 0.0, math.pi / 2),
        (-hw + c, hh - c, math.pi / 2, math.pi),
        (-hw + c, -hh + c, math.pi, 1.5 * math.pi),
    ]
    for cx, cz, a0, a1 in arcs:
        for k in range(corner_segs + 1):
            a = a0 + (a1 - a0) * (k / corner_segs)
            pts.append((cx + c * math.cos(a), y, cz + c * math.sin(a)))
    return pts


def lancet_points(w: float, h: float, arch_h: float, n_arch: int = 10) -> list[tuple[float, float]]:
    """Gothic lancet outline (x, z), centred on the origin: flat base, pointed arch on top."""
    if w <= 0 or h <= 0 or arch_h <= 0 or arch_h >= h:
        raise ValueError(f"lancet needs 0 < arch_h < h and positive w, got {(w, h, arch_h)!r}")
    if n_arch < 1:
        raise ValueError(f"n_arch must be >= 1, got {n_arch!r}")
    hw, hh = w / 2.0, h / 2.0
    z_spring = hh - arch_h
    pts: list[tuple[float, float]] = [(-hw, -hh), (hw, -hh), (hw, z_spring)]
    for k in range(1, n_arch + 1):
        t = k / n_arch
        u = 1.0 - t
        x = u * u * hw + 2 * u * t * (hw * 0.82)
        z = u * u * z_spring + 2 * u * t * (z_spring + arch_h * 0.68) + t * t * hh
        pts.append((x, z))
    for k in range(1, n_arch + 1):
        t = k / n_arch
        u = 1.0 - t
        x = 2 * u * t * (-hw * 0.82) + t * t * (-hw)
        z = u * u * hh + 2 * u * t * (z_spring + arch_h * 0.68) + t * t * z_spring
        pts.append((x, z))
    return pts


def convex_crt_grid(
    width: float,
    height: float,
    y_base: float,
    bulge: float,
    nx: int = 44,
    nz: int = 34,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int, int]],
    list[tuple[float, float]],
]:
    """Convex CRT dome facing -Y: ``(verts, quad faces, per-vertex UVs)``.

    Vertices run row by row (``(nx + 1) * (nz + 1)``). The rim sits at ``y_base`` and the centre
    bulges towards the camera (smaller Y) by ``bulge``. UVs span 0..1 across the whole grid.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"CRT size must be positive, got {width!r} x {height!r}")
    if nx < 1 or nz < 1:
        raise ValueError(f"CRT grid needs nx, nz >= 1, got {nx!r}, {nz!r}")
    hw, hh = width / 2.0, height / 2.0
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    for j in range(nz + 1):
        v = j / nz
        nz_n = 2.0 * v - 1.0
        for i in range(nx + 1):
            u = i / nx
            nx_n = 2.0 * u - 1.0
            dome = (1.0 - nx_n * nx_n * 0.88) * (1.0 - nz_n * nz_n * 0.88)
            verts.append((-hw + width * u, y_base - bulge * max(0.0, dome), -hh + height * v))
            uvs.append((u, v))
    stride = nx + 1
    faces = [
        (j * stride + i, j * stride + i + 1, (j + 1) * stride + i + 1, (j + 1) * stride + i)
        for j in range(nz)
        for i in range(nx)
    ]
    return verts, faces, uvs
