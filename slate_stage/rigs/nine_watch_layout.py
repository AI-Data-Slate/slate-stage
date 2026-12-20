"""Pure geometry of Nine's left-facing listening view (``MK3_WATCH``, EP16 Scene 05 v6/v7).

The view is a set of hash-pinned layers cut from the approved R045 painting (see the ``watch``
variant of ``assets/rigs/skull_mk3/manifest.yaml``). Every layer position lives in one shared
pixel frame (x right, y down) whose origin point is the skull anchor ``angles.json["origin"]``;
that anchor is the same R045 ``feet`` point the rest of the Nine rig is placed on, so a cast mark
places both views identically. No bpy, no Pillow: pytest covers it without Blender.

Rules carried from the owner reviews (#49 and the IX scroll correction):

* the counter-view is the corrected R045 view, never a mirrored or L045 alternate;
* the jaw stays closed: this view is for listening only;
* the parchment is mounted inside the braincase on the skull midline, slightly aft
  (``PAPER_SOCKET``), the mount is hidden behind the skull, and the sheet is the rearmost layer;
  it is driven by the skull transform only (never by speech and never by the jaw or a
  temple/rear mount), so the old ``paper.hinge`` of ``angles.json`` is deliberately ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

WATCH_VIEW = "MK3_WATCH"
R045_DONOR_SHA = "494ab435bf9ca514ccc465e10d76a55d541c64e6d84dd52ce2405dcac71f80b8"
VIEW_DEGREES = -10.5  # station.json MK3_WATCH: leans the whole head towards the screen
MPP = 1.8 / 1909.0  # metres per paint pixel: R045 is 1909 px for the 1.8 m card
# Cranial socket, paint px, +x aft (away from the face) and +y down from the anchor. The v7
# socket is (0, 0.185, -0.080) in 1000-px head units: midline, 185 px low, 80 px aft.
PAPER_SOCKET = (80.0, 185.0)
PAPER_LENGTH_PX = 1139.0
CLAW_LAG = {"far_claw": 4, "near_claw": 6}
CLAW_GAIN = {"far_claw": -0.86, "near_claw": -0.72}
CLAW_LAG_GAIN = 0.65
# Card depth in metres along +Y (the camera is at -Y): paper rearmost, claws nearest.
DEPTH_M = {"paper": 0.012, "head": 0.0, "far_claw": -0.002, "near_claw": -0.004}
DRAW_ORDER = ("paper", "head", "far_claw", "near_claw")


@dataclass(frozen=True)
class WatchCard:
    name: str
    png: str
    size_px: tuple[int, int]
    pivot_px: tuple[float, float]  # shared-frame point the card pivots on (before the view roll)
    pivot_pct: tuple[float, float]  # same point as card percent (x of width, y of height)
    local_xz: tuple[float, float]  # card pivot, metres, relative to the anchor, view roll applied
    roll_deg: float  # rest rotation about the card pivot (image sense, + = clockwise)
    depth_m: float


def _rotate(point: tuple[float, float], degrees: float) -> tuple[float, float]:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return (c * point[0] - s * point[1], s * point[0] + c * point[1])


def check_angles(meta: dict) -> None:
    """Fail closed on a wrong view, donor painting or hardware handedness."""
    if meta.get("view") != WATCH_VIEW:
        raise ValueError("Left angle required")
    if meta.get("donor") != R045_DONOR_SHA:
        raise ValueError("Wrong IX source painting")
    if not meta["slats"][0] < meta["optic"][0] or meta["seal"][0] >= meta["optic"][0]:
        raise ValueError("Wrong IX hardware handedness")


def _world(point: tuple[float, float], origin: tuple[float, float]) -> tuple[float, float]:
    x, y = _rotate((point[0] - origin[0], point[1] - origin[1]), VIEW_DEGREES)
    return (x * MPP, -y * MPP)


def layout(meta: dict, sizes: dict[str, tuple[int, int]]) -> dict[str, WatchCard]:
    """Cards of the listening view keyed by layer name, from ``angles.json`` + PNG sizes."""
    check_angles(meta)
    origin = (float(meta["origin"][0]), float(meta["origin"][1]))
    cards: dict[str, WatchCard] = {}
    for name in ("head", "far_claw", "near_claw"):
        row = meta["layers"][name]
        w, h = sizes[name]
        x0, y0 = row["xy"]
        hinge = row["hinge"]
        px = (float(hinge[0]), float(hinge[1])) if hinge is not None else (float(x0), float(y0))
        pct = ((px[0] - x0) / w * 100.0, (px[1] - y0) / h * 100.0)
        cards[name] = WatchCard(
            name, f"{name}.png", (w, h), px, pct, _world(px, origin), VIEW_DEGREES, DEPTH_M[name]
        )
    w, h = sizes["paper"]
    mount = (origin[0] + PAPER_SOCKET[0], origin[1] + PAPER_SOCKET[1])
    cards["paper"] = WatchCard(
        "paper",
        "paper.png",
        (w, h),
        mount,
        (50.0, 0.0),
        _world(mount, origin),
        0.0,
        DEPTH_M["paper"],
    )
    return cards


def paper_height_m() -> float:
    return PAPER_LENGTH_PX * MPP


def claw_settle(name: str, tilt_deg: float, lagged_tilt_deg: float) -> float:
    """Extra claw roll (degrees): the hands trail the skull and never follow speech."""
    return CLAW_GAIN[name] * (tilt_deg - CLAW_LAG_GAIN * lagged_tilt_deg)
