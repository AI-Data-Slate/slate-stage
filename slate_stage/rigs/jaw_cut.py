"""Port of the warp rig's jaw ``cut`` onto the Nine card rig (on by default).

The rig JSON's ``cut`` block marks a bite seam: the upper teeth stay fixed and
the paint under the seam drops, with a dark mouth behind the teeth in the
moving layer. Pillow only (Blender's embedded Python has no numpy). A rig with
a ``cut`` block gets the fixed upper-teeth card unless ``SLATE_NINE_JAW_CUT=0``
or the rig sets ``"jaw_cut": false``; ``SLATE_NINE_JAW_CUT=1`` forces it on.
"""

from __future__ import annotations

import os
import statistics
from pathlib import Path

from PIL import Image

ENV_FLAG = "SLATE_NINE_JAW_CUT"


def jaw_cut_enabled(rig: dict) -> bool:
    if not rig.get("cut"):
        return False
    flag = os.environ.get(ENV_FLAG, "")
    if flag == "1":
        return True
    if flag == "0":
        return False
    return bool(rig.get("jaw_cut", True))


def _smooth(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def _columns(size: tuple[int, int], cut: dict) -> tuple[int, int, int, int]:
    w, h = size
    x0, x1 = (int(v / 100 * w) for v in cut["x"])
    y0, y1 = (int(v / 100 * h) for v in cut["search_y"])
    return max(0, x0), min(w, x1), max(0, y0), min(h, y1)


def seam_rows(image: Image.Image, cut: dict) -> dict[int, float]:
    """Bite seam row per column: darkest row of the search band, de-outliered."""
    rgba = image.convert("RGBA")
    w, _ = rgba.size
    x0, x1, y0, y1 = _columns(rgba.size, cut)
    px = rgba.load()
    k = max(3, int(0.012 * w))

    def lum(x: int, y: int) -> float:
        r, g, b, a = px[x, y]
        return (r + g + b) / 3.0 / max(a / 255.0, 1e-3)

    raw: dict[int, int] = {}
    for x in range(x0, x1):
        best_y, best = y0, float("inf")
        for y in range(y0, y1):
            xs = range(max(0, x - k), min(w, x + k + 1))
            mean = sum(lum(i, y) for i in xs) / len(xs)
            if mean < best:
                best, best_y = mean, y
        raw[x] = best_y
    cols = sorted(raw)
    kk = max(2, int(0.008 * w))
    smoothed: dict[int, float] = {}
    for i, x in enumerate(cols):
        window = [raw[c] for c in cols[max(0, i - 4 * kk) : i + 4 * kk + 1]]
        smoothed[x] = float(statistics.median(window))
    return smoothed


def jaw_cut_masks(image: Image.Image, cut: dict) -> tuple[Image.Image, Image.Image]:
    """(keep, fill) L masks: the fixed upper teeth and the dark mouth fill."""
    w, h = image.size
    x0, x1, _, _ = _columns(image.size, cut)
    seam = seam_rows(image, cut)
    up = float(cut["up"]) / 100 * h
    soft = 0.02 * w
    keep = Image.new("L", image.size, 0)
    fill = Image.new("L", image.size, 0)
    kp, fp = keep.load(), fill.load()
    for x in range(x0, x1):
        inx = _smooth((x - x0) / soft) * _smooth((x1 - x) / soft)
        inx_fill = _smooth((x - x0 - soft) / soft)
        line = seam[x]
        # Everything above the seam in these columns is fixed: paint left in
        # the moving card above the teeth would slide down over them (a tan
        # band) when the jaw opens.
        for y in range(0, min(h, int(line) + 2)):
            above = min(1.0, max(0.0, (line - y) / 1.5 + 0.5))
            v = (line - y) / up
            kp[x, y] = round(255 * inx * above)
            # Dark all the way to the top of the band: an opening as tall as
            # ``up`` must show only mouth, never raw skull paint.
            # Widen the right feather toward the exposed upper corner only.
            right = _smooth((x1 - soft - x) / (soft * (1 + _smooth(v))))
            fp[x, y] = round(255 * inx_fill * right * above * _smooth((1.02 - v) / 0.04))
    return keep, fill


def jaw_cut_pngs(
    source: Image.Image, jaw_png: Path, rig: dict, dest_dir: Path
) -> tuple[Path, Path]:
    """Write (jaw with teeth removed + dark fill, fixed upper-teeth card) PNGs."""
    from PIL import ImageChops

    cut = rig["cut"]
    keep, fill = jaw_cut_masks(source, cut)
    dark = tuple(round(255 * float(c)) for c in cut["fill"])
    with Image.open(jaw_png) as opened:
        jaw = opened.convert("RGBA")
    dark_layer = Image.new("RGBA", jaw.size, (*dark, 255))
    original_alpha = jaw.getchannel("A")
    # Dark wherever the fill is present at all; its softness rides on alpha.
    jaw = Image.composite(dark_layer, jaw, fill.point(lambda v: 255 if v else 0))
    # The moving card keeps only what is not fixed, plus the dark mouth fill
    # (hidden behind the fixed teeth until the jaw opens).
    fixed = ImageChops.multiply(keep, ImageChops.invert(fill))
    body = ImageChops.multiply(original_alpha, ImageChops.invert(fixed))
    # The fill is the mouth cavity, independent of the jaw card's own mask
    # (which the front/under clip lines clear): union it in, not multiply.
    # ...but never outside the skull's own silhouette (no spill into the plate).
    cavity = ImageChops.multiply(fill, source.convert("RGBA").getchannel("A"))
    jaw.putalpha(ImageChops.lighter(body, cavity))
    teeth = source.convert("RGBA")
    teeth.putalpha(ImageChops.multiply(teeth.getchannel("A"), keep))
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    jaw_out = dest_dir / "R045_jaw_cut.png"
    teeth_out = dest_dir / "R045_teeth.png"
    jaw.save(jaw_out)
    teeth.save(teeth_out)
    return jaw_out, teeth_out
