"""Full (1920x1080) + phone (390x219) readability gate for text on CRT glass.

    python -m slate_stage.qa.text_readability --frame F.png --camera cog_feed \\
        --display copy --layout-kind ordinary_copy [--json]

Exit 0 pass/skipped, 1 readability failure, 2 usage/input error. ``display none`` pairs with
``layout_kind none`` (and vice versa). Off-screen glass (``cog_close``) is skipped before any
crop; ``cog_gap`` shows a sliver of glass that must stay blank (``ink_ratio <= 0.002``).
Populated cards are measured at both sizes (the phone frame is the Lanczos downscale of the
full frame): WCAG contrast >= 4.5, ink occupancy in [0.05, 0.65] (text kinds), zero ink in
the outer 2 px glass ring, and (1080 only) median line-band height >= 24 px
(22 px for quotes). ``image`` cards instead need mean luma >= 25, luma std >= 12 and a
linear-luminance p95-p5 range >= 0.15.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from PIL import Image

from slate_stage.qa.ssim import UsageError
from slate_stage.sets.reliquary_math import BOXES, glass_rect_in_camera, text_card_rect_in_camera

DISPLAYS = ("none", "copy", "receipt", "copy+ask")
KINDS = ("ordinary_copy", "attributed_quote", "emblem", "image", "none")
FULL, PHONE = (1920, 1080), (390, 219)
MIN_CONTRAST = 4.5
OCC_RANGE = (0.05, 0.65)
INK_DELTA = 0.12
MIN_BAND = {"ordinary_copy": 24, "emblem": 24, "attributed_quote": 22}
MIN_MEAN_LUMA, MIN_LUMA_STD, MIN_RANGE = 25.0, 12.0, 0.15
MAX_GAP_INK = 0.002


_LIN = [
    (c / 255 / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4)
    for c in range(256)
]
_LR, _LG, _LB = ([0.2126 * v for v in _LIN], [0.7152 * v for v in _LIN], [0.0722 * v for v in _LIN])


def _lum(img: Image.Image, rect) -> tuple[list[list[float]], tuple[int, int, int, int]]:
    """Linear relative luminance rows of ``rect`` clipped to ``img`` (+ the clipped rect)."""
    x0, y0, x1, y1 = (
        max(rect[0], 0),
        max(rect[1], 0),
        min(rect[2], img.width),
        min(rect[3], img.height),
    )
    if x1 <= x0 or y1 <= y0:
        raise UsageError("glass rect is not in the frame")
    data = img.convert("RGB").crop((x0, y0, x1, y1)).tobytes()
    flat = [
        _LR[r] + _LG[g] + _LB[b] for r, g, b in zip(data[0::3], data[1::3], data[2::3], strict=True)
    ]
    w = x1 - x0
    return [flat[i : i + w] for i in range(0, len(flat), w)], (x0, y0, x1, y1)


def _pct(values: list[float], q: float) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, max(0, round(q / 100 * (len(v) - 1))))]


def _measure(img: Image.Image, camera: str, kind: str) -> dict:
    size = img.size
    glass, (gx0, gy0, gx1, gy1) = _lum(img, glass_rect_in_camera(camera, size))
    t = text_card_rect_in_camera(camera, size)
    tx0, ty0, tx1, ty1 = max(t[0], gx0), max(t[1], gy0), min(t[2], gx1), min(t[3], gy1)
    card = [row[tx0 - gx0 : tx1 - gx0] for row in glass[ty0 - gy0 : ty1 - gy0]]
    flat = [v for row in card for v in row]
    l_bg = _pct(flat, 25)
    thr = l_bg + INK_DELTA
    ring_ink = 0
    for y, row in enumerate(glass):
        in_card_rows = ty0 <= y + gy0 < ty1
        edge_row = y < 2 or y >= len(glass) - 2
        for x, v in enumerate(row):
            if (
                v >= thr
                and (edge_row or x < 2 or x >= len(row) - 2)
                and not (in_card_rows and tx0 <= x + gx0 < tx1)
            ):
                ring_ink += 1
    ink_rows = [[v >= thr for v in row] for row in card]
    n_ink = sum(map(sum, ink_rows))
    out: dict = {
        "size": list(size),
        "l_bg": l_bg,
        "ring_ink_px": ring_ink,
        "occupancy": n_ink / len(flat),
    }
    if kind == "image":
        enc = list(img.convert("L").crop((tx0, ty0, tx1, ty1)).tobytes())
        mean = sum(enc) / len(enc)
        std = (sum((v - mean) ** 2 for v in enc) / len(enc)) ** 0.5
        rng = _pct(flat, 95) - _pct(flat, 5)
        out.update(mean_luma=mean, luma_std=std, dynamic_range=rng, line_band_height_px=None)
        out["passed"] = (
            mean >= MIN_MEAN_LUMA and std >= MIN_LUMA_STD and rng >= MIN_RANGE and ring_ink == 0
        )
        return out
    inked = [v for row in card for v in row if v >= thr]
    l_fg = _pct(inked, 80) if inked else 0.0
    cr = (max(l_fg, l_bg) + 0.05) / (min(l_fg, l_bg) + 0.05)
    band = None
    if size == FULL:
        runs, n = [], 0
        for has in [*(sum(r) >= 3 for r in ink_rows), False]:
            if has:
                n += 1
            else:
                if n >= 4:
                    runs.append(n)
                n = 0
        band = float(statistics.median(runs)) if runs else 0.0
    out.update(contrast=cr, line_band_height_px=band)
    out["passed"] = (
        cr >= MIN_CONTRAST
        and OCC_RANGE[0] <= out["occupancy"] <= OCC_RANGE[1]
        and ring_ink == 0
        and (band is None or band >= MIN_BAND[kind])
    )
    return out


def check_cog_gap_blank(frame_1080: Image.Image, frame_390: Image.Image) -> dict:
    """Visible ``cog_gap`` glass sliver must carry no text/emblem ink at either size."""
    sizes = {}
    for img in (frame_1080, frame_390):
        rows, _ = _lum(img, glass_rect_in_camera("cog_gap", img.size))
        flat = [v for row in rows for v in row]
        thr = INK_DELTA  # absolute: a self-referential p25 floor hides ink on a lit sliver
        sizes[f"{img.size[0]}x{img.size[1]}"] = sum(v >= thr for v in flat) / len(flat)
    worst = max(sizes.values())
    return {"ink_ratio": worst, "by_size": sizes, "passed": worst <= MAX_GAP_INK}


def check(frame: Image.Image, camera: str, display: str, layout_kind: str) -> dict:
    if camera not in BOXES:
        raise UsageError(f"unknown camera {camera!r}; expected one of {sorted(BOXES)}")
    if display not in DISPLAYS:
        raise UsageError(f"unknown display {display!r}; expected one of {list(DISPLAYS)}")
    if layout_kind not in KINDS:
        raise UsageError(f"unknown layout-kind {layout_kind!r}; expected one of {list(KINDS)}")
    if (display == "none") != (layout_kind == "none"):
        raise UsageError(f"display {display!r} cannot pair with layout-kind {layout_kind!r}")
    result: dict = {"camera": camera, "display": display, "layout_kind": layout_kind}
    gx0, gy0, gx1, gy1 = glass_rect_in_camera(camera, FULL)
    on_screen = gx1 > 0 and gy1 > 0 and gx0 < FULL[0] and gy0 < FULL[1]
    if display == "none" and not on_screen:
        return {**result, "skipped": True, "passed": True}  # never crop a negative rect
    full = frame.convert("RGB")
    if full.size != FULL:
        full = full.resize(FULL, Image.Resampling.LANCZOS)
    phone = full.resize(PHONE, Image.Resampling.LANCZOS)
    if display == "none":
        res = check_cog_gap_blank(full, phone)
        return {**result, "skipped": False, **res}
    if not on_screen:
        raise UsageError(f"camera {camera!r} glass is off-screen but display is {display!r}")
    sizes = {
        "1080": _measure(full, camera, layout_kind),
        "390": _measure(phone, camera, layout_kind),
    }
    return {
        **result,
        "skipped": False,
        "sizes": sizes,
        "passed": all(s["passed"] for s in sizes.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.qa.text_readability", description=__doc__)
    parser.add_argument("--frame", required=True, type=Path)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--display", required=True)
    parser.add_argument("--layout-kind", required=True)
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        try:
            frame = Image.open(args.frame)
            frame.load()
        except OSError as exc:
            raise UsageError(f"cannot read {args.frame}: {exc}") from exc
        result = check(frame, args.camera, args.display, args.layout_kind)
    except UsageError as exc:
        print(f"text_readability: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    elif result["skipped"]:
        print(f"text_readability {result['camera']} skipped")
    else:
        print(f"text_readability {result['camera']} {args.layout_kind} passed={result['passed']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
