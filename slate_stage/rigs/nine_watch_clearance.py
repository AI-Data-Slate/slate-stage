"""Per-frame clearance of the cloth parchment against Nine's pincers and the skull (``MK3_WATCH``).

The shared paint frame (``nine_watch_layout``) is rasterised with Pillow only. For every frame of a
skull track (tilt + hover channels, never speech) the 9 x 33 scroll-v7 cloth (``nine_scroll``) is
solved once for the whole track, projected into the LINK counter-view and compared with the same
alpha the Blender bake places: the two pincers (trailing the skull exactly as ``nine_watch.bake``
keys them) and the opaque head. This is the engine's version of the v7 ``clearance7`` gate:

* ``min_gap_px``       smallest sheet-to-pincer distance over every frame (v7 LINK gate: >= 12 px);
* ``overlap_frames``   frames where the sheet touches a pincer (must be 0);
* ``pin_alpha_min``    smallest skull opacity under the nine top-row (cranial pin) points
                       (255 = hidden inside the opaque skull);
* ``min_underlap_px``  smallest count of sheet pixels hidden behind the skull on any frame.

The mesh quads are rasterised whole (a superset of the torn-tip ink), so the gap is conservative.
``measure_rest`` is the cheap check used by the unit tests; ``measure_track`` is the full sweep
(``slate_stage.tools.scroll_clearance`` runs it over a 3,671-frame scene track).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from . import nine_scroll as ns
from . import nine_watch_layout as wl

INK = 88  # alpha counted as painted ink / hardware (matches the v7 clearance gate)
GAP_LIMIT = 40
ROLL_AGREEMENT_DEG = 1e-3  # skull tilt vs baked carrier roll (deg), after the convention offset
PAD = 320  # paint px around the union of all layers at rest (tilt + cloth sway)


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


@dataclass(frozen=True)
class MatteCoverage:
    """What the v7 ``backing`` matte (``body.png``) removes from the painted R045 receipt.

    ``receipt`` is the old painted paper: R045 ink the matte does not keep. ``clean_cast`` clears
    it only inside the receipt box, so the matte must cover *all* of it there and change nothing
    outside the box (``receipt_outside_box_px == 0``) nor add ink R045 never had.
    """

    receipt_px: int  # old painted paper (R045 ink minus matte), all inside the receipt box
    receipt_outside_box_px: int
    matte_extra_px: int  # matte ink that is not R045 ink (must be 0)
    receipt: Image.Image  # that old paper as a mask in the R045 frame
    cleared: Image.Image | None = None  # the part of it the matte really clears (inside the box)

    def as_dict(self) -> dict:
        return {
            "receipt_px": self.receipt_px,
            "receipt_outside_box_px": self.receipt_outside_box_px,
            "matte_extra_px": self.matte_extra_px,
        }


def matte_coverage(r045: Image.Image, body: Image.Image) -> MatteCoverage:
    """Measure the matte against the painted R045 art and fail closed if it does not clean it.

    Raises ``ValueError`` when the matte is not exactly the receipt-free R045 body: it adds ink,
    leaves old painted paper outside the cleared box, or removes nothing (a no-op matte would let
    the old receipt show under the 9 x 33 cloth).
    """
    if r045.size != wl.R045_SIZE or body.size != wl.BODY_SIZE:
        raise ValueError(f"Wrong IX matte frame: R045 {r045.size}, body {body.size}")

    def ink(img: Image.Image) -> Image.Image:
        return img.convert("RGBA").getchannel("A").point(lambda v: 255 if v > INK else 0)

    painted = ink(r045)
    kept = Image.new("L", painted.size, 0)
    kept.paste(ink(body), wl.MATTE_XY)
    receipt = ImageChops.multiply(painted, ImageChops.invert(kept))
    extra = ImageChops.multiply(kept, ImageChops.invert(painted))
    x0, x1 = wl.RECEIPT_BOX_X
    box = (x0, wl.RECEIPT_BOX_Y0, x1, painted.size[1])
    inside = receipt.crop(box).histogram()[255]
    total = receipt.histogram()[255]
    cleared = Image.new("L", receipt.size, 0)
    cleared.paste(receipt.crop(box), box[:2])
    result = MatteCoverage(total, total - inside, extra.histogram()[255], receipt, cleared)
    if result.receipt_px == 0:
        raise ValueError("IX backing matte removes no painted receipt: old paper would show")
    if result.receipt_outside_box_px or result.matte_extra_px:
        raise ValueError(
            "IX backing matte does not clean exactly the receipt box: "
            f"{result.receipt_outside_box_px} old paper px outside it, "
            f"{result.matte_extra_px} px of ink R045 never had"
        )
    return result


@dataclass(frozen=True)
class Clearance:
    frames: int
    min_gap_px: float
    overlap_frames: int
    pin_alpha_min: int
    min_underlap_px: int
    closest_frame: int
    receipt_px: int = 0  # old painted paper the backing matte removes (R045 frame)
    receipt_under_cloth_max_px: int = 0  # most of it the cloth ever lies over (matte hides it)
    # Composited visibility, per frame, of the old painted paper (R045 ink the matte does not keep):
    # ``exposed`` = covered by neither the opaque cloth nor the opaque head (only the matte hides
    # it); ``visible`` = exposed AND not cleared by the matte either. Gate: visible == 0.
    old_paper_exposed_max_px: int = 0
    old_paper_visible_max_px: int = 0
    old_paper_visible_frames: int = 0

    @property
    def overlap_px(self) -> int:  # alias kept for callers of the earlier single-pose API
        return self.overlap_frames

    def as_dict(self) -> dict:
        return {
            "frames": self.frames,
            "min_gap_px": self.min_gap_px,
            "overlap_frames": self.overlap_frames,
            "pin_alpha_min": self.pin_alpha_min,
            "min_underlap_px": self.min_underlap_px,
            "closest_frame": self.closest_frame,
            "receipt_px": self.receipt_px,
            "receipt_under_cloth_max_px": self.receipt_under_cloth_max_px,
            "old_paper_exposed_max_px": self.old_paper_exposed_max_px,
            "old_paper_visible_max_px": self.old_paper_visible_max_px,
            "old_paper_visible_frames": self.old_paper_visible_frames,
        }


class Rig:
    """The art of one rig, thresholded once; masks are placed in a shared cropped canvas."""

    def __init__(self, meta: dict, art_dir: Path):
        art_dir = Path(art_dir)
        self.meta = meta
        images = {n: Image.open(art_dir / f"{n}.png").convert("RGBA") for n in wl.ALL_LAYERS}
        self.sizes = {n: im.size for n, im in images.items()}
        wl.layout(meta, self.sizes)  # fail closed on a wrong view / donor / socket / matte size
        # The backing matte must exactly clean the old painted receipt (R045.png is staged beside
        # it); the old paper is then carried by the skull to measure what the cloth lies over.
        with Image.open(art_dir / "R045.png") as r045:
            self.matte = matte_coverage(r045, images["body"])
        self.receipt = self.matte.receipt
        self.origin = (float(meta["origin"][0]), float(meta["origin"][1]))
        self.alpha = {n: im.getchannel("A") for n, im in images.items()}
        self.mask = {n: a.point(lambda v: 255 if v > INK else 0) for n, a in self.alpha.items()}
        self.view = _about(wl.VIEW_DEGREES, self.origin)
        x0 = y0 = 1e9
        x1 = y1 = -1e9
        for name in ("head", "far_claw", "near_claw"):
            x, y = meta["layers"][name]["xy"]
            w, h = self.sizes[name]
            x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x + w), max(y1, y + h)
        y1 = max(y1, self.origin[1] + wl.PAPER_SOCKET[1] + ns.LENGTH * 1000.0)
        self.off = (int(x0 - PAD), int(y0 - PAD))
        self.size = (int(x1 - x0 + 2 * PAD), int(y1 - y0 + 2 * PAD))

    def place(self, name: str, matrix, *, raw: bool = False) -> Image.Image:
        """Mask of layer ``name`` moved by the paint-frame ``matrix`` into the shared canvas.

        ``raw`` keeps the painted alpha (0-255) instead of the thresholded ink mask.
        """
        x, y = self.meta["layers"][name]["xy"]
        full = _mul(_shift(-self.off[0], -self.off[1]), _mul(matrix, _shift(x, y)))
        inv = _inverse_rigid(full)
        return (self.alpha if raw else self.mask)[name].transform(
            self.size,
            Image.Transform.AFFINE,
            (inv[0][0], inv[0][1], inv[0][2], inv[1][0], inv[1][1], inv[1][2]),
            Image.Resampling.NEAREST,
        )

    def place_receipt(self, matrix) -> Image.Image:
        """The old painted receipt (R045 frame, origin 0, 0) carried by the same skull matrix."""
        full = _mul(_shift(-self.off[0], -self.off[1]), _mul(matrix, _shift(*wl.MATTE_XY)))
        inv = _inverse_rigid(full)
        return self.receipt.transform(
            self.size,
            Image.Transform.AFFINE,
            (inv[0][0], inv[0][1], inv[0][2], inv[1][0], inv[1][1], inv[1][2]),
            Image.Resampling.NEAREST,
        )

    def place_cleared(self, matrix) -> Image.Image:
        """The part of the old paper the matte clears (inside the receipt box), same placement."""
        assert self.matte.cleared is not None
        full = _mul(_shift(-self.off[0], -self.off[1]), _mul(matrix, _shift(*wl.MATTE_XY)))
        inv = _inverse_rigid(full)
        return self.matte.cleared.transform(
            self.size,
            Image.Transform.AFFINE,
            (inv[0][0], inv[0][1], inv[0][2], inv[1][0], inv[1][1], inv[1][2]),
            Image.Resampling.NEAREST,
        )

    def root(self, tilt: float, hover_px: float, lateral_px: float = 0.0):
        """Everything on the skull rolls about the anchor with the tilt, then moves (lift, side)."""
        return _mul(_shift(lateral_px, -hover_px), _about(tilt, self.origin))

    def head_matrix(self, tilt: float, hover_px: float, lateral_px: float = 0.0):
        return _mul(self.root(tilt, hover_px, lateral_px), self.view)

    def claw_matrix(
        self, name: str, tilt: float, lagged: float, hover_px: float, lateral_px: float = 0.0
    ):
        hinge = self.meta["layers"][name]["hinge"]
        settle = _about(wl.claw_settle(name, tilt, lagged), (float(hinge[0]), float(hinge[1])))
        return _mul(self.root(tilt, hover_px, lateral_px), _mul(self.view, settle))

    def pin_at(self, tilt: float, hover_px: float, lateral_px: float = 0.0) -> tuple[float, float]:
        """Socket position in the paint frame for a skull pose (view roll, tilt, then move)."""
        x, y = ns.socket_px(tilt, hover_px)
        return (self.origin[0] + x + lateral_px, self.origin[1] + y)


def _sheet_mask(points: Sequence[tuple[float, float]], off: tuple[int, int], size):
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    pts = [(x - off[0], y - off[1]) for x, y in points]
    for r in range(ns.ROWS - 1):
        for c in range(ns.COLS - 1):
            a = r * ns.COLS + c
            draw.polygon([pts[a], pts[a + 1], pts[a + ns.COLS + 1], pts[a + ns.COLS]], fill=255)
    return mask


def _intersects(a: Image.Image, b: Image.Image) -> bool:
    return ImageChops.multiply(a, b).getbbox() is not None


def _gap(a: Image.Image, b: Image.Image, limit: int = GAP_LIMIT) -> float:
    """Chebyshev gap between two masks, capped at ``limit`` (0 = touching or overlapping)."""
    ba, bb = a.getbbox(), b.getbbox()
    if ba is None or bb is None:
        return float(limit)
    pad = limit + 2
    # only where the two boxes come within ``limit`` of each other can the gap be smaller
    box = (
        max(ba[0], bb[0]) - pad,
        max(ba[1], bb[1]) - pad,
        min(ba[2], bb[2]) + pad,
        min(ba[3], bb[3]) + pad,
    )
    box = (max(0, box[0]), max(0, box[1]), min(a.size[0], box[2]), min(a.size[1], box[3]))
    if box[0] >= box[2] or box[1] >= box[3]:
        return float(limit)
    a, b = a.crop(box), b.crop(box)
    if a.getbbox() is None or b.getbbox() is None:
        return float(limit)
    step = 2
    grown = a
    for r in range(0, limit + 1, step):
        if r:
            grown = grown.filter(ImageFilter.MaxFilter(2 * step + 1))
        if _intersects(grown, b):
            return float(max(0, r - step)) if r else 0.0
    return float(limit)


def _count(mask: Image.Image) -> int:
    box = mask.getbbox()
    return 0 if box is None else sum(mask.crop(box).histogram()[1:])


def visible_old_paper(
    receipt: Image.Image, cleared: Image.Image, sheet: Image.Image, head: Image.Image
) -> tuple[int, int]:
    """(exposed, visible) px of the old painted paper in one composited frame.

    All masks share one canvas. ``exposed`` is old paper neither the opaque cloth nor the opaque
    head covers (only the matte hides it); ``visible`` is what is left once the matte's cleared
    region is removed too, i.e. old paper that would really show next to the new cloth.
    """
    exposed = ImageChops.subtract(ImageChops.subtract(receipt, sheet), head)
    visible = ImageChops.subtract(exposed, cleared)
    return _count(exposed), _count(visible)


def check_roll_agreement(
    tilt: Sequence[float], drive: Sequence[Sequence[float]], *, roll_offset_deg: float = 0.0
) -> None:
    """Fail closed unless the skull tilt matches the baked carrier roll under its convention.

    The roll is an observable the channel inversion cannot fake (a pin-position check against
    the same inversion is circular). ``roll_offset_deg`` is the roll the carrier holds on top of
    the skull tilt: 0 for a ``scroll_sim`` scene bake (the rig adds the view roll itself),
    ``VIEW_DEGREES`` for ``nine_scroll.carrier``. A wrong convention (e.g. +10.5 deg) fails.
    """
    for t, (tl, d) in enumerate(zip(tilt, drive, strict=True)):
        off = math.degrees(d[3]) - tl
        if abs(off - roll_offset_deg) > ROLL_AGREEMENT_DEG:
            raise ValueError(
                f"skull tilt disagrees with the baked carrier roll at frame {t}: "
                f"roll - tilt = {off:.4f} deg, expected {roll_offset_deg:.4f} deg"
            )


def measure_track(
    meta: dict,
    art_dir: Path,
    tilt: Sequence[float],
    hover_px: Sequence[float],
    *,
    lateral_px: Sequence[float] | None = None,
    drive: Sequence[Sequence[float]] | None = None,
    surface: Sequence[Sequence[tuple[float, float, float]]] | None = None,
    gap_limit: int = GAP_LIMIT,
    progress: Callable[[int, int], None] | None = None,
    drive_roll_offset_deg: float = 0.0,
) -> Clearance:
    """Sweep every frame of a skull track through the cloth and the placed layers.

    ``tilt`` / ``hover_px`` / ``lateral_px`` are the skull's roll (deg), lift (px, + up) and side
    shift (px, + right) per frame. With no ``drive`` / ``surface`` the cloth is solved here from
    a carrier built out of those channels (synthetic tracks, unit tests). A real scene passes its
    own baked ``drive`` (``scroll_motion.npz`` ``root``) and solved ``surface`` (``points``) and
    nothing is reconstructed: the skull channels only place the head, claws and pin.
    ``min_gap_px`` is exact below ``gap_limit`` and equals it when every frame is farther away.
    """
    rig = Rig(meta, art_dir)
    side = list(lateral_px) if lateral_px is not None else [0.0] * len(tilt)
    if not len(tilt) == len(hover_px) == len(side):
        raise ValueError("skull channels differ in length")
    if drive is None:
        drive = ns.carrier(tilt, hover_px)
    elif len(drive) == len(tilt):
        check_roll_agreement(tilt, drive, roll_offset_deg=drive_roll_offset_deg)
    if surface is None:
        surface = ns.solve(drive)
    if len(drive) != len(surface) or len(drive) != len(tilt):
        raise ValueError("carrier, surface and skull channels differ in length")
    min_gap, closest = 1e9, 0
    overlaps = 0
    pin_min, underlap_min, receipt_max = 255, 10**9, 0
    exposed_max = visible_max = visible_frames = 0
    for t, (points, d) in enumerate(zip(surface, drive, strict=True)):
        pin = rig.pin_at(tilt[t], hover_px[t], side[t])
        xy = ns.project(points, pin, d[:3])
        sheet = _sheet_mask(xy, rig.off, rig.size)
        head_m = rig.head_matrix(tilt[t], hover_px[t], side[t])
        head = rig.place("head", head_m)
        frame_gap, touched = 1e9, False
        for name, lag in wl.CLAW_LAG.items():
            lagged = tilt[max(0, t - lag)]
            claw = rig.place(name, rig.claw_matrix(name, tilt[t], lagged, hover_px[t], side[t]))
            if _intersects(sheet, claw):
                touched, frame_gap = True, 0.0
            else:
                frame_gap = min(frame_gap, _gap(sheet, claw, gap_limit))
        overlaps += touched
        if frame_gap < min_gap:
            min_gap, closest = frame_gap, t
        opacity = rig.place("head", head_m, raw=True)
        for c in range(ns.COLS):
            x, y = round(xy[c][0] - rig.off[0]), round(xy[c][1] - rig.off[1])
            inside = 0 <= x < rig.size[0] and 0 <= y < rig.size[1]
            pin_min = min(pin_min, int(opacity.getpixel((x, y))) if inside else 0)  # type: ignore[arg-type]
        underlap_min = min(underlap_min, _count(ImageChops.multiply(sheet, head)))
        # Old painted paper the cloth lies over this frame: the backing matte removes all of it.
        placed = rig.place_receipt(head_m)
        receipt_max = max(receipt_max, _count(ImageChops.multiply(sheet, placed)))
        # Composited visibility: old paper no opaque cloth / head covers and the matte does not
        # clear. Independent of the matte's own receipt mask; it must be 0 on every frame.
        exposed, visible = visible_old_paper(placed, rig.place_cleared(head_m), sheet, head)
        exposed_max = max(exposed_max, exposed)
        visible_max = max(visible_max, visible)
        visible_frames += visible > 0
        if progress and t % 250 == 0:
            progress(t, len(drive))
    return Clearance(
        len(drive),
        min_gap,
        overlaps,
        int(pin_min),
        underlap_min,
        closest,
        rig.matte.receipt_px,
        receipt_max,
        exposed_max,
        visible_max,
        visible_frames,
    )


def measure_rest(meta: dict, art_dir: Path, frames: int = 60) -> Clearance:
    """A still, level skull: the cloth settles and hangs under gravity."""
    return measure_track(meta, art_dir, [0.0] * frames, [0.0] * frames)
