"""Public, deterministic 1280x960 CRT glass card renderer (no private ``cogitator`` dependency).

    python -m slate_stage.glass_layout --manifest long_manifest.json --scene-id scene_01 \\
        --out-dir glass [--font-dir DIR] [--asset-root DIR]

``render_card`` draws ``ordinary_copy``, ``attributed_quote``, ``emblem`` and ``image`` cards
inside ``CRT_SAFE_BOX`` at per-camera font floors (``cog_feed`` / ``cog_wide``). Copy that does
not fit at the floor raises ``GlassOversetError``; there is no silent shrink below the floor or
clipping. Fonts resolve ``font_dir`` -> ``$SLATE_FONT_DIR`` -> ``<repo>/assets/fonts`` (each
``<dir>/<name>`` then ``<dir>/gothic/<name>``); a missing font raises ``FontNotFoundError``.
The batch CLI exits 2 on any ``GlassLayoutError`` or ``spec_sha256`` mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont

from slate_stage.sets.reliquary_math import CRT_CANVAS, CRT_SAFE_BOX, glass_rect_in_camera

BASE = (8, 54, 14)
GRID = (12, 64, 20)
CHROME = (48, 214, 88)
CORE = (96, 242, 114)
BONE = (224, 226, 128)
AMBER = (238, 178, 72)
RED = (242, 118, 108)
BLANK_BASE = (8, 28, 12)
TONES = {"amber": AMBER, "green": CHROME, "red": RED, "bone": BONE}
METRIC_STYLE = {  # tone -> (border, value colour, fill)
    "ok": (CHROME, CORE, BASE),
    "amber": (AMBER, BONE, (44, 32, 8)),
    "alert": (RED, AMBER, (48, 14, 14)),
}
KINDS = ("ordinary_copy", "attributed_quote", "emblem", "image")
FONT_FILES = {
    "display": "Cinzel.ttf",
    "body": "Spectral-SemiBold.ttf",
    "mono": "ShareTechMono-Regular.ttf",
}
REPO_FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
FONT_ENV = "SLATE_FONT_DIR"
IMAGE_TINT = (0.88, 1.00, 0.88)
PAD = 48
HEADROOM = 30  # start this many px above the floor (fill the card) and shrink to it in 2 px steps

# Sparse cog_feed ordinary_copy growth: a card whose floor-plan flow uses <= SPARSE_FILL of the
# padded box may grow its kicker/status up to MONO_SPARSE_MAX px (cap height > 44 px projected
# at 1080) and title/body up to SPARSE_EXTRA px beyond HEADROOM, never past SPARSE_MAX_FILL.
SPARSE_FILL = 0.6
SPARSE_MAX_FILL = 0.86
SPARSE_EXTRA = 36
MONO_SPARSE_MAX = 72
# Short-tail cog_feed attributed_quote: a quote with a stranded final line (see _stranded_tail)
# and at most SHORT_TAIL_MAX_LINES lines whose
# floor plan uses <= SHORT_TAIL_FILL may grow its tag/source/status (one shared size, < the
# quote size) and quote within SPARSE_MAX_FILL, without re-wrapping or merging any line.
SHORT_TAIL_MAX_LINES = 5
SHORT_TAIL_FILL = 0.75
STRANDED_TAIL_RATIO = 0.25  # last line <= this share of the mean preceding line advance

# camera -> role floors (em px) and the max ordinary-copy body lines
FLOORS = {
    "cog_feed": dict(title=52, body=38, quote=36, attr=34, mono=34, lines=8),
    "cog_wide": dict(title=68, body=58, quote=54, attr=52, mono=52, lines=4),
}


class GlassLayoutError(Exception):
    """Base class; every subclass maps to CLI exit 2."""


class FontNotFoundError(GlassLayoutError):
    pass


class GlassOversetError(GlassLayoutError):
    pass


class GlassAssetError(GlassLayoutError):
    pass


class GlassSpecError(GlassLayoutError):
    pass


@dataclass(frozen=True)
class LayoutReport:
    camera: Literal["cog_feed", "cog_wide"]
    card_kind: Literal["ordinary_copy", "attributed_quote", "emblem", "image"]
    font_sizes_px: dict[str, int]
    min_cap_height_1080_px: float
    min_cap_height_390_px: float
    line_count: int
    safe_box: tuple[int, int, int, int]
    sha256: str


# ----------------------------------------------------------------------------- fonts


def _font_path(role: str, font_dir: Path | None) -> Path:
    name = FONT_FILES[role]
    dirs: list[Path] = []
    if font_dir is not None:
        dirs.append(Path(font_dir).expanduser())
    if os.environ.get(FONT_ENV):
        dirs.append(Path(os.environ[FONT_ENV]).expanduser())
    dirs.append(REPO_FONT_DIR)
    for d in dirs:
        for cand in (d / name, d / "gothic" / name):
            if cand.is_file():
                return cand
    raise FontNotFoundError(f"font {name} not found in {[str(d) for d in dirs]}")


@lru_cache(maxsize=256)
def _load(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError as exc:
        raise FontNotFoundError(f"cannot load font {path}: {exc}") from exc


def _cap_height(font: ImageFont.FreeTypeFont) -> float:
    box = font.getbbox("H", anchor="ls")
    return float(box[3] - box[1])


# ----------------------------------------------------------------------------- spec


def _tone(name: Any) -> tuple[int, int, int]:
    if not isinstance(name, str) or name not in TONES:
        raise GlassSpecError(f"unknown status_tone {name!r}; expected one of {sorted(TONES)}")
    return TONES[name]


def _strs(value: Any, where: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return value.split("\n")
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return [p for v in value for p in v.split("\n")]
    raise GlassSpecError(f"{where} must be a string or list of strings")


def _opt_str(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise GlassSpecError(f"{where} must be a string")
    return value


def _metrics(raw: Any) -> list[tuple[str, str, str]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise GlassSpecError("receipt.metrics must be a list")
    out = []
    for m in raw:
        if (
            not isinstance(m, (list, tuple))
            or len(m) != 3
            or not all(isinstance(x, str) for x in m)
            or m[2] not in METRIC_STYLE
        ):
            raise GlassSpecError(
                f"malformed metric {m!r}; expected [label, value, 'ok'|'amber'|'alert']"
            )
        out.append((m[0], m[1], m[2]))
    return out


def _hot(raw: Any, n: int) -> set[int]:
    if raw is None:
        return set()
    if not isinstance(raw, list) or any(isinstance(i, bool) or not isinstance(i, int) for i in raw):
        raise GlassSpecError("receipt.hot / emphasis must be a list of ints")
    return {i for i in raw if 0 <= i < n}  # out-of-range indices are ignored


def infer_kind(spec: dict[str, Any]) -> str:
    kind = spec.get("layout_kind")
    if kind is None:
        kind = (
            "image"
            if "image" in spec
            else "emblem"
            if spec.get("emblem")
            else "attributed_quote"
            if ("receipt" in spec or "quote" in spec)
            else "ordinary_copy"
        )
    if kind not in KINDS:
        raise GlassSpecError(f"unknown layout_kind {kind!r}; expected one of {list(KINDS)}")
    return kind


# ----------------------------------------------------------------------------- background


def _scanline(img: Image.Image) -> None:
    lut = [3 * c // 5 for c in range(256)] * 3
    for y in range(0, img.height, 5):
        img.paste(img.crop((0, y, img.width, y + 1)).point(lut), (0, y))


def background(kind: str, size: tuple[int, int] = CRT_CANVAS) -> Image.Image:
    img = Image.new("RGB", size, BASE)
    if kind != "image":
        d = ImageDraw.Draw(img)
        x0, y0, x1, y1 = 36, 36, 1244, 924
        for x in range(x0 - x0 % 32 + (32 if x0 % 32 else 0), x1, 32):
            d.line([(x, y0), (x, y1 - 1)], fill=GRID)
        for y in range(y0 - y0 % 32 + (32 if y0 % 32 else 0), y1, 32):
            d.line([(x0, y), (x1 - 1, y)], fill=GRID)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=CHROME, width=2)
    _scanline(img)
    return img


def blank_card(size: tuple[int, int] = CRT_CANVAS) -> Image.Image:
    img = Image.new("RGB", size, BLANK_BASE)
    lut = [round(c * 0.60) for c in range(256)] * 3
    for y in range(0, size[1], 5):
        img.paste(img.crop((0, y, size[0], y + 1)).point(lut), (0, y))
    return img


# ----------------------------------------------------------------------------- flow


class _Flow:
    """Vertical stack of text ops inside the padded safe box; checks overset."""

    def __init__(self, fonts: dict[str, str], center: bool = False):
        sx0, sy0, sx1, sy1 = CRT_SAFE_BOX
        self.x0, self.x1 = sx0 + PAD, sx1 - PAD
        self.top, self.bottom = sy0 + PAD, sy1 - PAD
        self.fonts = fonts
        self.center = center
        self.y = self.top
        self.ops: list[tuple] = []
        self.bottom_ops: list[tuple] = []  # (lines, role, size, color) pinned to the bottom
        self.sizes: dict[str, int] = {}
        self.caps: list[float] = []
        self.reserved = 0

    def font(self, role: str, size: int) -> ImageFont.FreeTypeFont:
        f = _load(self.fonts[role], size)
        self.caps.append(_cap_height(f))
        return f

    def wrap(self, text: str, f: ImageFont.FreeTypeFont) -> list[str]:
        width = self.x1 - self.x0
        words, lines, cur = text.split(), [], ""
        for w in words or [""]:
            trial = f"{cur} {w}".strip()
            if f.getlength(trial) <= width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        for ln in lines:
            if f.getlength(ln) > width:
                raise GlassOversetError(f"line {ln[:40]!r} wider than the safe box at {f.size}px")
        return lines

    def _lh(self, f, ratio: float) -> int:
        return round(f.size * ratio)

    def add(self, role, size, texts, color, ratio=1.25, gap=0, name=None, colors=None) -> int:
        """Wrap and queue ``texts``; ``colors[i]`` overrides ``color`` per source line."""
        f = self.font(role, size)
        if name:
            self.sizes[name] = size
        self.y += gap
        n = 0
        for i, t in enumerate(texts):
            c = colors[i] if colors else color
            for ln in self.wrap(t, f):
                lh = self._lh(f, ratio)
                base = self.y + (lh + f.getmetrics()[0] - f.getmetrics()[1]) // 2
                self.ops.append(("text", ln, base, f, c))
                self.y += lh
                n += 1
        return n

    def pin_bottom(self, role, size, text, color, name) -> None:
        f = self.font(role, size)
        self.sizes[name] = size
        lines = self.wrap(text, f)
        self.reserved = len(lines) * self._lh(f, 1.3) + 16
        self.bottom_ops = [(lines, f, color)]

    def block(self, height: int, op: tuple, gap: int = 0) -> None:
        self.y += gap
        self.ops.append((*op, self.y))
        self.y += height

    def finish(self) -> None:
        if self.y + self.reserved > self.bottom:
            raise GlassOversetError(
                f"copy needs {self.y + self.reserved - self.top}px but only "
                f"{self.bottom - self.top}px fit at the font floor"
            )
        if self.bottom_ops:
            lines, f, color = self.bottom_ops[0]
            lh = self._lh(f, 1.3)
            y = self.bottom - len(lines) * lh
            for ln in lines:
                base = y + (lh + f.getmetrics()[0] - f.getmetrics()[1]) // 2
                self.ops.append(("text", ln, base, f, color))
                y += lh

    def draw(self, img: Image.Image) -> None:
        d = ImageDraw.Draw(img)
        mid = (self.x0 + self.x1) // 2
        for op in self.ops:
            if op[0] == "text":
                _, text, base, f, color = op
                if self.center:
                    d.text((mid, base), text, font=f, fill=color, anchor="ms")
                else:
                    d.text((self.x0, base), text, font=f, fill=color, anchor="ls")
            elif op[0] == "metrics":
                _, items, f, y = op
                _draw_metrics(d, items, f, self.x0, self.x1, y)
            elif op[0] == "emblem":
                _draw_emblem(d, mid, op[1], op[-1])


def _metric_rows(items, f, x0, x1):
    rows, cur, w = [], [], 0
    for label, value, tone in items:
        bw = round(f.getlength(f"{label} {value}")) + 32
        if cur and w + bw + 16 > x1 - x0:
            rows.append(cur)
            cur, w = [], 0
        cur.append((label, value, tone, bw))
        w += bw + 16
    if cur:
        rows.append(cur)
    return rows


def _draw_metrics(d, items, f, x0, x1, y):
    bh = round(f.size * 1.5)
    for r, row in enumerate(_metric_rows(items, f, x0, x1)):
        x = x0
        top = y + r * (bh + 12)
        for label, value, tone, bw in row:
            border, vcol, fill = METRIC_STYLE[tone]
            d.rectangle([x, top, x + bw, top + bh], fill=fill, outline=border, width=2)
            base = top + bh // 2 + f.size // 3
            d.text((x + 16, base), label, font=f, fill=border, anchor="ls")
            d.text((x + 16 + f.getlength(label + " "), base), value, font=f, fill=vcol, anchor="ls")
            x += bw + 16


def _draw_emblem(d, cx, h, y):
    """Pure-Pillow arch + optic + ternary bars, centred at ``cx`` in a box ``h`` px tall."""
    w = round(h * 1.6)
    left, right = cx - w // 2, cx + w // 2
    d.arc([left, y, right, y + 2 * (h - 8)], 180, 360, fill=CHROME, width=h // 24)
    d.line([(left, y + h - 8), (left, y + h)], fill=CHROME, width=h // 24)
    d.line([(right, y + h - 8), (right, y + h)], fill=CHROME, width=h // 24)
    r = h // 3
    cy = y + h // 2 + 6
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=CORE)
    d.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], fill=BASE)
    d.ellipse([cx - r // 5, cy - r // 5, cx + r // 5, cy + r // 5], fill=CORE)
    for i, k in enumerate((-1, 0, 1)):
        bx = cx + k * round(h * 0.22)
        bh = round(h * (0.16 + 0.06 * i))
        d.rectangle([bx - h // 14, y + h - bh, bx + h // 14, y + h], fill=CHROME)


# ----------------------------------------------------------------------------- planners


def _plan(
    kind, spec, fl: _Flow, floor: dict, bump: int, mono: int | None = None, attr: int | None = None
) -> int:
    status = _opt_str(spec.get("status"), "status")
    tone = _tone(spec.get("status_tone", "green"))
    mono = floor["mono"] if mono is None else mono
    if kind == "ordinary_copy":
        header = _opt_str(spec.get("header"), "header")
        kicker = _opt_str(spec.get("kicker"), "kicker")
        ask = _opt_str(spec.get("ask"), "ask")
        if status:
            fl.pin_bottom("mono", mono, status, tone, "status")
        if header:
            fl.add("mono", mono, [header], CHROME, 1.3, name="mono")
        if kicker:
            fl.add("mono", mono, [kicker], AMBER, 1.3, 8, name="mono")
        fl.add(
            "display",
            floor["title"] + bump,
            _strs(spec.get("title"), "title"),
            CORE,
            1.2,
            12,
            "title",
        )
        n = fl.add(
            "body", floor["body"] + bump, _strs(spec.get("lines"), "lines"), BONE, 1.25, 16, "body"
        )
        if ask:
            n += fl.add("body", floor["body"] + bump, [ask], AMBER, 1.25, 12, "body")
        fl.finish()
        if n > floor["lines"]:
            raise GlassOversetError(f"{n} body lines exceed the {floor['lines']}-line limit")
        return n
    if kind == "attributed_quote":
        rc = spec.get("receipt", {})
        if not isinstance(rc, dict):
            raise GlassSpecError("receipt must be an object")
        quote = _strs(rc.get("quote", spec.get("quote")), "receipt.quote")
        hot = _hot(rc.get("hot", spec.get("emphasis")), len(quote))
        source = _opt_str(rc.get("source", spec.get("attribution")), "source")
        tag = _opt_str(rc.get("tag", spec.get("kicker")), "tag")
        metrics = _metrics(rc.get("metrics"))
        status = status or _opt_str(spec.get("source_status"), "source_status")
        if status:
            fl.pin_bottom("mono", mono, status, tone, "status")
        if tag:
            fl.add("mono", mono, [tag], AMBER, 1.3, name="mono")
        n = fl.add(
            "body", floor["quote"] + bump, quote, BONE, 1.25, 12, "quote",
            colors=[AMBER if i in hot else BONE for i in range(len(quote))],
        )  # fmt: skip
        if source:
            fl.add(
                "mono",
                floor["attr"] if attr is None else attr,
                [f"— {source}"],
                CHROME,
                1.3,
                16,
                "attr",
            )
        if metrics:
            f = fl.font("mono", mono)
            rows = len(_metric_rows(metrics, f, fl.x0, fl.x1))
            bh = round(f.size * 1.5)
            fl.block(rows * (bh + 12), ("metrics", metrics, f), 16)
        fl.finish()
        return n
    if kind == "emblem":
        kicker = _opt_str(spec.get("kicker"), "kicker")
        if status:
            fl.pin_bottom("mono", mono, status, tone, "status")
        if kicker:
            fl.add("mono", mono, [kicker], AMBER, 1.3, name="mono")
        eh = 420 + 3 * bump
        fl.block(eh, ("emblem", eh), 12)
        n = fl.add(
            "display",
            floor["title"] + bump,
            _strs(spec.get("title"), "title"),
            CORE,
            1.2,
            16,
            "title",
        )
        fl.finish()
        return n
    raise GlassSpecError(f"unplannable kind {kind!r}")


def _used(fl: _Flow) -> float:
    """Fraction of the padded safe-box height the planned flow (plus pinned status) occupies."""
    return (fl.y + fl.reserved - fl.top) / (fl.bottom - fl.top)


def _grow_sparse(spec, fonts, floor, base: _Flow) -> tuple[_Flow, int] | None:
    """Deterministic bounded growth for a sparse feed ordinary-copy card.

    Tries the largest tiny-label (kicker/status) size first, then the largest title/body
    bump, and keeps the first plan that fits within ``SPARSE_MAX_FILL`` of the box and
    keeps mono <= body < title. Returns ``None`` (caller keeps the floor plan) otherwise.
    """
    for mono in range(MONO_SPARSE_MAX, floor["mono"], -2):
        for bump in range(HEADROOM + SPARSE_EXTRA, HEADROOM - 1, -2):
            if mono > floor["body"] + bump:
                continue
            fl = _Flow(fonts)
            try:
                n = _plan("ordinary_copy", spec, fl, floor, bump, mono)
            except GlassOversetError:
                continue
            if _used(fl) <= SPARSE_MAX_FILL:
                return fl, n
    return None


def _stranded_tail(spec, fonts, floor) -> bool:
    """True when the quote's final wrapped line is a stranded orphan.

    General rule on unscaled glyph advance at the floor quote size: the last line is at most
    ``STRANDED_TAIL_RATIO`` of the mean advance of the preceding lines (needs >= 2 lines).
    """
    rc = spec.get("receipt", {})
    if not isinstance(rc, dict):
        return False
    quote = _strs(rc.get("quote", spec.get("quote")), "receipt.quote")
    fl = _Flow(fonts)
    f = _load(fl.fonts["body"], floor["quote"])
    try:
        lines = [ln for t in quote for ln in fl.wrap(t, f)]
    except GlassOversetError:
        return False
    if len(lines) < 2:
        return False
    widths = [f.getlength(ln) for ln in lines]
    prior = sum(widths[:-1]) / (len(widths) - 1)
    return prior > 0 and widths[-1] <= STRANDED_TAIL_RATIO * prior


def _grow_short_tail(spec, fonts, floor, base_n: int) -> tuple[_Flow, int] | None:
    """Deterministic bounded growth for a short feed attributed quote (see SHORT_TAIL_MAX_LINES).

    Largest shared tag/source/status size first, then the largest quote bump; keeps the first
    plan that fits in ``SPARSE_MAX_FILL``, keeps the line count and mono == attr == status < quote.
    """
    for mono in range(MONO_SPARSE_MAX, floor["mono"], -2):
        for bump in range(HEADROOM + SPARSE_EXTRA, HEADROOM - 1, -2):
            if mono >= floor["quote"] + bump:
                continue
            fl = _Flow(fonts)
            try:
                n = _plan("attributed_quote", spec, fl, floor, bump, mono, mono)
            except GlassOversetError:
                continue
            if n == base_n and _used(fl) <= SPARSE_MAX_FILL:
                return fl, n
    return None


def _fit(kind, spec, fonts, floor, camera=None):
    last: GlassOversetError | None = None
    for bump in range(HEADROOM, -1, -2):
        fl = _Flow(fonts, center=kind == "emblem")
        try:
            n = _plan(kind, spec, fl, floor, bump)
        except GlassOversetError as exc:
            last = exc
            continue
        if (
            kind == "ordinary_copy"
            and camera == "cog_feed"
            and bump == HEADROOM
            and _used(fl) <= SPARSE_FILL
        ):
            grown = _grow_sparse(spec, fonts, floor, fl)
            if grown is not None:
                return grown
        if (
            kind == "attributed_quote"
            and camera == "cog_feed"
            and bump == HEADROOM
            and n <= SHORT_TAIL_MAX_LINES
            and _used(fl) <= SHORT_TAIL_FILL
            and _stranded_tail(spec, fonts, floor)
        ):
            grown = _grow_short_tail(spec, fonts, floor, n)
            if grown is not None:
                return grown
        return fl, n
    raise GlassOversetError(str(last))


# ----------------------------------------------------------------------------- image card


def _resolve_asset(rel: Any, asset_root: Path | None) -> Path:
    if asset_root is None:
        raise GlassAssetError("image card needs asset_root")
    if not isinstance(rel, str) or not rel:
        raise GlassAssetError("image must be a non-empty relative POSIX path")
    p = PurePosixPath(rel)
    if rel.startswith("/") or p.is_absolute() or ".." in p.parts or "\\" in rel:
        raise GlassAssetError(f"image path {rel!r} must be relative POSIX without '..'")
    try:
        root = Path(asset_root).resolve(strict=True)
        target = (root / rel).resolve(strict=True)
        target.relative_to(root)
    except (OSError, ValueError) as exc:
        raise GlassAssetError(
            f"image {rel!r} escapes or is missing under asset_root: {exc}"
        ) from exc
    return target


def _render_image(spec, fonts, floor, asset_root, img):
    path = _resolve_asset(spec.get("image"), asset_root)
    try:
        with Image.open(path) as im:
            photo = im.convert("RGB")
    except Exception as exc:  # Pillow raises many types for undecodable files
        raise GlassAssetError(f"cannot decode image {path.name}: {exc}") from exc
    credit = _opt_str(spec.get("credit"), "credit")
    fl = _Flow(fonts)
    sizes, strip, caps = {}, 0, []
    if credit:
        cf = fl.font("mono", floor["mono"])
        lines = fl.wrap(credit, cf)
        lh = round(cf.size * 1.3)
        strip = len(lines) * lh + 16
        sizes["credit"] = floor["mono"]
        caps = fl.caps
    x0, y0, x1, y1 = CRT_SAFE_BOX
    box = (x0 + 2, y0 + 2, x1 - 2, y1 - 2 - strip)
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bh < 100:
        raise GlassOversetError("credit strip leaves no room for the image")
    k = min(bw / photo.width, bh / photo.height)
    fitted = photo.resize(
        (max(1, round(photo.width * k)), max(1, round(photo.height * k))), Image.Resampling.LANCZOS
    )
    tint = [
        c.point([round(v * t) for v in range(256)])
        for c, t in zip(fitted.split(), IMAGE_TINT, strict=True)
    ]
    fitted = Image.merge("RGB", tint)
    img.paste(fitted, (box[0] + (bw - fitted.width) // 2, box[1] + (bh - fitted.height) // 2))
    d = ImageDraw.Draw(img)
    if credit:
        y = box[3]
        for ln in lines:
            base = y + (lh + cf.getmetrics()[0] - cf.getmetrics()[1]) // 2 + 8
            d.text((fl.x0, base), ln, font=cf, fill=BONE, anchor="ls")
            y += lh
    d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=CHROME, width=2)
    return sizes, caps, len(lines) if credit else 0


# ----------------------------------------------------------------------------- public API


MIN_SIZE = (320, 240)  # smallest supported downscaled export


def render_card(
    spec: dict[str, Any],
    *,
    camera: Literal["cog_feed", "cog_wide"],
    size: tuple[int, int] = CRT_CANVAS,
    font_dir: Path | None = None,
    asset_root: Path | None = None,
) -> tuple[Image.Image, LayoutReport]:
    if camera not in FLOORS:
        raise GlassSpecError(f"camera {camera!r} must be one of {sorted(FLOORS)}")
    if len(size) != 2 or size[0] < MIN_SIZE[0] or size[1] < MIN_SIZE[1]:
        raise GlassSpecError(f"size {tuple(size)} is below the minimum {MIN_SIZE}")
    if size[0] > CRT_CANVAS[0] or size[1] > CRT_CANVAS[1]:
        raise GlassSpecError(f"size {tuple(size)} exceeds the CRT canvas {tuple(CRT_CANVAS)}")
    kind = infer_kind(spec)
    floor = FLOORS[camera]
    fonts = {role: str(_font_path(role, font_dir)) for role in FONT_FILES}
    img = background(kind)
    if kind == "image":
        sizes, caps, n = _render_image(spec, fonts, floor, asset_root, img)
    else:
        fl, n = _fit(kind, spec, fonts, floor, camera)
        fl.draw(img)
        sizes, caps = fl.sizes, fl.caps
    v = (glass_rect_in_camera(camera)[3] - glass_rect_in_camera(camera)[1]) / CRT_CANVAS[1]
    cap = min(caps) if caps else 0.0
    digest = hashlib.sha256(img.tobytes()).hexdigest()
    report = LayoutReport(
        camera=camera,
        card_kind=kind,
        font_sizes_px=dict(sizes),
        min_cap_height_1080_px=round(cap * v, 3),
        min_cap_height_390_px=round(cap * v * 390 / 1920, 3),
        line_count=n,
        safe_box=CRT_SAFE_BOX,
        sha256=digest,
    )
    if tuple(size) != CRT_CANVAS:
        img = img.resize(tuple(size), Image.Resampling.LANCZOS)
    return img, report


# ----------------------------------------------------------------------------- spec hash + batch


def spec_digest(spec: dict[str, Any]) -> str:
    body = {k: v for k, v in spec.items() if k != "spec_sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_spec_sha(spec: dict[str, Any]) -> str:
    """Return ``spec_sha256`` after checking it against the canonical digest (§2.1)."""
    h = spec.get("spec_sha256")
    if not isinstance(h, str) or h != spec_digest(spec):
        raise GlassSpecError(f"spec_sha256 mismatch (declared {h!r}, computed {spec_digest(spec)})")
    return h


def write_blank(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "glass_blank.png"
    blank_card().save(path)
    return path


def render_manifest(
    manifest: dict[str, Any],
    scene_id: str,
    out_dir: Path,
    font_dir: Path | None = None,
    asset_root: Path | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [write_blank(out_dir)]
    for w in manifest.get("windows", []):
        spec = w.get("glass_spec")
        if w.get("scene_id") != scene_id or w.get("route") != "candidate_stage" or spec is None:
            continue
        h = verify_spec_sha(spec)
        camera = w.get("camera")
        png, meta = out_dir / f"glass_{h[:12]}.png", out_dir / f"glass_{h[:12]}.spec.json"
        if meta.is_file():
            prior = json.loads(meta.read_text(encoding="utf-8"))
            if prior.get("camera") != camera:
                raise GlassSpecError(f"{h[:12]} is used by both {prior.get('camera')} and {camera}")
            if prior.get("spec") != spec:
                raise GlassSpecError(f"{h[:12]} prefix collides with a different spec")
            if png.is_file() and hashlib.sha256(png.read_bytes()).hexdigest() == prior.get(
                "sha256"
            ):
                continue
        img, report = render_card(spec, camera=camera, font_dir=font_dir, asset_root=asset_root)
        img.save(png)
        record = {
            "spec": spec,
            "camera": camera,
            "png": png.name,
            "sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
            "layout": asdict(report),
        }
        meta.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written += [png, meta]
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.glass_layout", description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--font-dir", type=Path, default=None)
    parser.add_argument("--asset-root", type=Path, default=None)
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        root = args.asset_root if args.asset_root is not None else args.manifest.parent
        written = render_manifest(manifest, args.scene_id, args.out_dir, args.font_dir, root)
    except (GlassLayoutError, OSError, ValueError) as exc:
        print(f"glass_layout: {exc}", file=sys.stderr)
        return 2
    for p in written:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
