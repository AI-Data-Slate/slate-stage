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

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

WATCH_VIEW = "MK3_WATCH"
R045_DONOR_SHA = "494ab435bf9ca514ccc465e10d76a55d541c64e6d84dd52ce2405dcac71f80b8"
VIEW_DEGREES = -10.5  # station.json MK3_WATCH: leans the whole head towards the screen
MPP = 1.8 / 1909.0  # metres per paint pixel: R045 is 1909 px for the 1.8 m card
# Cranial socket (scroll-v7 ``scroll_sim.SOCKET``): (0, 0.185, -0.080) in 1000-px head units
# (+Y down, +Z toward the face), i.e. exactly on the skull midline (zero lateral offset), 185 px
# below the anchor and 80 px aft (toward the back of the head, hidden inside the braincase).
PAPER_SOCKET_HEAD = (0.0, 0.185, -0.080)
PAPER_MOUNT = "cranial_base.midline_aft"
PAPER_LATERAL_PX = PAPER_SOCKET_HEAD[0] * 1000.0  # must stay 0: never a temple / jaw mount
# The counter-view camera is yawed 30 deg from the face normal, so the 80 px of depth aft shows
# as sin(30 deg) * 80 = 40 px toward the back of the head in this picture plane and the 185 px
# drop is unchanged. scroll-v7 ``test_mount7`` asserts exactly that: (x - cx) * -1 == -40 and
# y - cy == 185 for the LINK counter-view (origin 478, 553).
VIEW_YAW_DEG = 30.0
PAPER_SOCKET = (
    -PAPER_SOCKET_HEAD[2] * 1000.0 * math.sin(math.radians(VIEW_YAW_DEG)),
    PAPER_SOCKET_HEAD[1] * 1000.0,
)
# art files; paper.png = the cloth albedo, body.png = the v7 clean-body matte (a mask, see below)
ALL_LAYERS = ("head", "far_claw", "near_claw", "paper", "body")
# The v7 ``backing`` matte is the R045 body with the old painted receipt (the hanging scroll and
# its underside hardware) removed, in the R045 frame (origin 0, 0). ``parchment.clean_cast`` uses it
# as an alpha MASK on the painted receipt box; it is never a visible card (drawn, a right-facing
# R045 skull would ghost behind the left-facing watch head). So it is bound, sized, placed and
# measured here (``nine_watch_clearance.matte_coverage``), but deliberately absent from DRAW_ORDER.
MATTE_LAYERS = ("body",)
MATTE_XY = (0, 0)
# clean_cast clears the painted receipt only inside this box of the R045 frame (x0, x1; y from
# RECEIPT_BOX_Y0 to the bottom of the frame): the old sheet hung from y 894 between x 274 and 526.
RECEIPT_BOX_X = (274, 526)
RECEIPT_BOX_Y0 = 894
R045_SIZE = (887, 1909)
BODY_SIZE = (887, 1236)
CLAW_LAG = {"far_claw": 4, "near_claw": 6}
CLAW_GAIN = {"far_claw": -0.86, "near_claw": -0.72}
CLAW_LAG_GAIN = 0.65
# Card depth in metres along +Y (the camera is at -Y): paper rearmost, claws nearest.
DEPTH_M = {"body": 0.016, "paper": 0.012, "head": 0.0, "far_claw": -0.002, "near_claw": -0.004}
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
    # The v7 binding (angles.json ``parchment``) is mandatory: a v6 file (``paper.hinge``, no
    # ``parchment`` block) must never stage, or the midline guard below would silently not run.
    parchment = meta.get("parchment")
    if not isinstance(parchment, dict):
        raise ValueError("Stage the v7 watch binding: angles.json has no parchment block")
    if "socket" not in parchment or tuple(parchment["socket"]) != PAPER_SOCKET_HEAD:
        raise ValueError("Wrong IX parchment socket (cranial midline required)")
    if parchment.get("mount") != PAPER_MOUNT or parchment.get("driver") != "nine_skull":
        raise ValueError("Wrong IX parchment mount (cranial base, skull-driven required)")
    for key in ("albedo", "backing"):
        if not _is_sha(parchment.get(key)):
            raise ValueError(f"IX parchment binding is missing its {key} sha256")


def _is_sha(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def check_binding(meta: dict, art_dir: Path) -> None:
    """Fail closed unless the staged art is exactly what the v7 ``parchment`` block names.

    ``albedo`` is the sheet texture (``paper.png``) and ``backing`` the clean actor matte
    (``body.png``: the skull body with the old painted receipt removed). The v7 scene never draws
    the old paper again: the only sheet is the 9 x 33 cloth, hung behind the opaque head layer, so
    the matte must be staged and byte-identical or the old painted paper could show under it.
    """
    check_angles(meta)
    art_dir = Path(art_dir)
    parchment = meta["parchment"]
    for key, name in (("albedo", "paper.png"), ("backing", "body.png")):
        path = art_dir / name  # the matte and the albedo are both mandatory, byte-pinned
        if not path.is_file():
            raise ValueError(f"Stage the v7 watch binding: {name} missing from {art_dir}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != parchment[key]:
            raise ValueError(f"Changed IX layer: {name} does not match the parchment {key}")
    if meta["layers"].get("paper") is not None:
        raise ValueError("v6 paper layer still bound: the v7 sheet is the cloth, not a card")


def check_station(station: dict, meta_sha: str) -> None:
    """The scene station's LINK ``watch`` binding must name exactly this ``angles.json``."""
    watch = station["LINK"]["watch"]
    if watch.get("view") != WATCH_VIEW or watch.get("degrees") != VIEW_DEGREES:
        raise ValueError("Wrong IX station view")
    if watch.get("binding") != meta_sha:
        raise ValueError("Station binds a different angles.json")


def check_not_speaking(jaw: float) -> None:
    """Fail closed: a speaking Nine must cut to the live R045 dialogue angle, never this view."""
    if jaw:
        raise ValueError("IX speaking: cut to the live dialogue angle")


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
    # The matte sits in the R045 frame at (0, 0), behind everything, un-rolled (it is a mask).
    bw, bh = sizes["body"]
    if (bw, bh) != BODY_SIZE:
        raise ValueError(f"Wrong IX backing matte size {bw}x{bh}: expected {BODY_SIZE}")
    cards["body"] = WatchCard(
        "body",
        "body.png",
        (bw, bh),
        (float(MATTE_XY[0]), float(MATTE_XY[1])),
        (0.0, 0.0),
        _world((float(MATTE_XY[0]), float(MATTE_XY[1])), origin),
        0.0,
        DEPTH_M["body"],
    )
    return cards


def paper_height_m(size_px: tuple[int, int]) -> float:
    """Sheet length in metres: the paper PNG is painted in the same frame as the head card."""
    return size_px[1] * MPP


def claw_settle(name: str, tilt_deg: float, lagged_tilt_deg: float) -> float:
    """Extra claw roll (degrees): the hands trail the skull and never follow speech."""
    return CLAW_GAIN[name] * (tilt_deg - CLAW_LAG_GAIN * lagged_tilt_deg)
