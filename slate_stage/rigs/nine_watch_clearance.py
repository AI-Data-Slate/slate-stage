"""Alpha-level clearance of the ``MK3_WATCH`` parchment against Nine's two pincers.

The shared paint frame (``nine_watch_layout``) is rasterised with Pillow only: every layer's
alpha is placed exactly as ``blender/rigs/nine_watch.py`` places and keys it, and the sheet's ink
is compared with the pincer alpha over a sweep of the skull tilt channel (the only driver of the
sheet, never speech). This mirrors the intent of the v7 ``clearance7`` gate (zero overlap, a
positive minimum gap, the cranial pin hidden inside the opaque skull) for the engine's rigid
sheet; it is a 2D projection check of the listening view, not a general solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

from . import nine_watch_layout as wl

INK = 88  # alpha counted as painted ink / hardware (matches the v7 clearance gate)
TILT_SWEEP = tuple(float(t) for t in range(-5, 6))  # +/-5 deg: the Nine tilt clamp
MARGIN = 400  # canvas border around the head frame, paint px


def _mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _about(degrees: float, centre: tuple[float, float]):
    """Rotation (image sense, + = clockwise on a y-down canvas) about ``centre``."""
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    cx, cy = centre
    return [[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy], [0.0, 0.0, 1.0]]


def _shift(dx: float, dy: float):
    return [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]


def _inverse_rigid(m):
    (a, b, tx), (c, d, ty), _ = m
    det = a * d - b * c
    ia, ib, ic, id_ = d / det, -b / det, -c / det, a / det
    return [[ia, ib, -(ia * tx + ib * ty)], [ic, id_, -(ic * tx + id_ * ty)], [0.0, 0.0, 1.0]]


def _canvas_size(sizes: dict[str, tuple[int, int]]) -> tuple[int, int]:
    return (
        max(w for w, _ in sizes.values()) + 2 * MARGIN + 1100,
        max(h for _, h in sizes.values()) + 2 * MARGIN + 700,
    )


def _place(alpha: Image.Image, xy: tuple[float, float], matrix, canvas: tuple[int, int]):
    """Alpha mask of ``alpha`` (top-left at ``xy``) moved by ``matrix`` on the canvas."""
    full = _mul(matrix, _shift(xy[0] + MARGIN, xy[1] + MARGIN))
    inv = _inverse_rigid(full)
    mask = alpha.point(lambda v: 255 if v > INK else 0)
    return mask.transform(
        canvas,
        Image.Transform.AFFINE,
        (inv[0][0], inv[0][1], inv[0][2], inv[1][0], inv[1][1], inv[1][2]),
        Image.Resampling.NEAREST,
    )


@dataclass(frozen=True)
class Clearance:
    min_gap_px: float
    overlap_px: int
    pin_alpha_min: int  # opacity of the skull under the sheet's top row (255 = fully hidden)
    worst_tilt: float


def _dilate(mask: Image.Image, radius: int) -> Image.Image:
    return mask.filter(ImageFilter.MaxFilter(2 * radius + 1)) if radius else mask


def _gap(a: Image.Image, b: Image.Image, limit: int = 40) -> float:
    """Chebyshev gap between two masks, capped at ``limit`` (0 = touching or overlapping)."""
    ba, bb = a.getbbox(), b.getbbox()
    if ba is None or bb is None:
        return float(limit)
    pad = limit + 2
    box = (
        max(0, min(ba[0], bb[0]) - pad),
        max(0, min(ba[1], bb[1]) - pad),
        max(ba[2], bb[2]) + pad,
        max(ba[3], bb[3]) + pad,
    )
    a, b = a.crop(box), b.crop(box)
    step = 2
    grown = a
    for r in range(0, limit + 1, step):
        if r:
            grown = grown.filter(ImageFilter.MaxFilter(2 * step + 1))  # incremental 5x5
        if _intersects(grown, b):
            return float(max(0, r - step)) if r else 0.0
    return float(limit)


def _intersects(a: Image.Image, b: Image.Image) -> bool:
    return ImageChops.multiply(a, b).getbbox() is not None


def measure(meta: dict, art_dir: Path, tilts=TILT_SWEEP) -> Clearance:
    """Smallest sheet-to-pincer gap over the tilt sweep, from ``angles.json`` + the layer PNGs."""
    art_dir = Path(art_dir)
    images = {n: Image.open(art_dir / f"{n}.png").convert("RGBA") for n in wl.ALL_LAYERS}
    sizes = {n: im.size for n, im in images.items()}
    cards = wl.layout(meta, sizes)
    origin = (float(meta["origin"][0]), float(meta["origin"][1]))
    canvas = _canvas_size(sizes)
    view = _about(wl.VIEW_DEGREES, origin)
    alpha = {n: im.getchannel("A") for n, im in images.items()}

    head = _place(alpha["head"], meta["layers"]["head"]["xy"], view, canvas)
    pin = cards["paper"].pivot_px
    pin_view = wl._rotate((pin[0] - origin[0], pin[1] - origin[1]), wl.VIEW_DEGREES)
    pin_x, pin_y = origin[0] + pin_view[0], origin[1] + pin_view[1]
    pin_alpha = head.getpixel((round(pin_x + MARGIN), round(pin_y + MARGIN)))

    worst = Clearance(1e9, 0, 255, 0.0)
    for tilt in tilts:
        # the whole listener rolls with the skull tilt about the anchor; compare in the root
        # frame, where the claws trail the tilt and the sheet is plumb (cancels it) plus sway.
        sheet_matrix = _about(wl.sheet_roll_deg(tilt), (pin_x, pin_y))
        sw, _sh = sizes["paper"]
        sheet = _place(alpha["paper"], (pin_x - sw / 2.0, pin_y), sheet_matrix, canvas)
        # the claws trail the skull: the lagged tilt is anywhere between rest and the tilt itself
        for lagged in (0.0, tilt, -tilt):
            for name in ("far_claw", "near_claw"):
                hinge = meta["layers"][name]["hinge"]
                settle = wl.claw_settle(name, tilt, lagged)
                m = _mul(view, _about(settle, (float(hinge[0]), float(hinge[1]))))
                claw = _place(alpha[name], meta["layers"][name]["xy"], m, canvas)
                overlap = _count(sheet, claw)
                gap = _gap(sheet, claw)
                if overlap or gap < worst.min_gap_px:
                    worst = Clearance(gap, max(overlap, worst.overlap_px), pin_alpha, tilt)
    return Clearance(worst.min_gap_px, worst.overlap_px, int(pin_alpha), worst.worst_tilt)


def _count(a: Image.Image, b: Image.Image) -> int:
    both = ImageChops.multiply(a, b)
    box = both.getbbox()
    if box is None:
        return 0
    return sum(1 for v in both.crop(box).getdata() if v)
