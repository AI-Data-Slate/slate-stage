"""Deterministic Cogitator Primus math HUD renderer (pure Python + Pillow, no bpy/numpy).

Provides the house emerald/amber/bone phosphor palette, per-character math glyph
fallback (zero missing-glyph boxes), vector-hat rendering, bezel safe-area boxes,
and reusable Formula Bar / Watch Pane / Pinned Mechanism primitives.
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 1280

# Cogitator Primus house phosphor palette
BG = (6, 18, 11)
CORE = (196, 255, 206)
BRIGHT = (72, 248, 108)
MID = (42, 196, 76)
DIM = (22, 108, 44)
GRID_COL = (18, 66, 32)
AMBER = (244, 182, 68)
AMBER_HOT = (255, 224, 148)
BONE = (238, 228, 200)
RED = (255, 92, 78)
RED_DARK = (74, 16, 14)

# Safe margins inside the curved CRT bezel & above the vox grille
SAFE_TOP_INDENT = 152
SAFE_SIDE_PAD = 64
SAFE_BOTTOM_Y = 1002  # bottom ~21% clear of vox grille intrusion

_DEFAULT_FONT_DIRS = (
    Path(__file__).resolve().parents[2] / "assets" / "fonts",
    Path.home() / "lab" / "youtube-pilot" / "assets" / "fonts",
    Path.home() / "lab" / "youtube-pilot" / "assets" / "fonts" / "gothic",
    Path("/usr/share/fonts/TTF"),
    Path("/usr/share/fonts/truetype/dejavu"),
)


def _find_font_file(candidates: tuple[str, ...], font_dirs: tuple[Path, ...]) -> Path | None:
    for d in font_dirs:
        if not d.is_dir():
            continue
        for name in candidates:
            p = d / name
            if p.is_file():
                return p
    return None


class FontBook:
    """Cached FreeType fonts with per-character math/Greek/subscript glyph fallback."""

    def __init__(self, extra_dirs: tuple[Path, ...] = ()) -> None:
        dirs = tuple(extra_dirs) + _DEFAULT_FONT_DIRS
        self.paths: dict[str, Path | None] = {
            "mono": _find_font_file(("ShareTechMono-Regular.ttf", "DejaVuSansMono.ttf"), dirs),
            "math_mono": _find_font_file(("DejaVuSansMono.ttf", "DejaVuSans.ttf"), dirs),
            "cinzel": _find_font_file(("Cinzel.ttf", "DejaVuSerif.ttf", "DejaVuSans.ttf"), dirs),
            "spectral": _find_font_file(
                ("Spectral-SemiBold.ttf", "DejaVuSerif.ttf", "DejaVuSans.ttf"), dirs
            ),
            "math_sans": _find_font_file(("DejaVuSans.ttf", "DejaVuSansMono.ttf"), dirs),
        }
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._glyph_cache: dict[tuple[str, int, str], bool] = {}

    def font(self, name: str, px: int) -> ImageFont.FreeTypeFont:
        key = (name, max(12, int(px)))
        if key not in self._cache:
            path = (
                self.paths.get(name) or self.paths.get("math_sans") or self.paths.get("math_mono")
            )
            if path is None:
                return ImageFont.load_default()  # pragma: no cover
            self._cache[key] = ImageFont.truetype(str(path), key[1])
        return self._cache[key]

    def has_glyph(self, font_name: str, px: int, ch: str) -> bool:
        key = (font_name, px, ch)
        if key not in self._glyph_cache:
            f = self.font(font_name, px)
            try:
                m_missing = f.getmask("\uffff")
                m_char = f.getmask(ch)
                if m_char.size == (0, 0):
                    ok = ch.isspace()
                elif (
                    m_missing.size != (0, 0)
                    and m_missing.size == m_char.size
                    and bytes(m_missing) == bytes(m_char)
                ):
                    ok = False
                else:
                    ok = True
            except Exception:
                ok = True
            self._glyph_cache[key] = ok
        return self._glyph_cache[key]

    def measure_rich(self, text: str, primary: str, fallback: str, px: int) -> float:
        w = 0.0
        f_prim = self.font(primary, px)
        f_fb = self.font(fallback, px)
        for ch in text:
            f = f_prim if self.has_glyph(primary, px, ch) else f_fb
            w += f.getlength(ch)
        return w

    def draw_rich(
        self,
        d: ImageDraw.ImageDraw,
        xy: tuple[float, float],
        text: str,
        primary: str,
        fallback: str,
        px: int,
        fill: tuple[int, int, int],
    ) -> float:
        x, y = xy
        f_prim = self.font(primary, px)
        f_fb = self.font(fallback, px)
        for ch in text:
            use_prim = self.has_glyph(primary, px, ch)
            f = f_prim if use_prim else f_fb
            dy = 0.0 if use_prim else -px * 0.04
            d.text((x, y + dy), ch, font=f, fill=fill)
            x += f.getlength(ch)
        return x

    def draw_hat(
        self,
        d: ImageDraw.ImageDraw,
        x: float,
        y: float,
        base_ch: str,
        sub_ch: str,
        px: int,
        fill: tuple[int, int, int],
    ) -> float:
        f = self.font("math_mono", px)
        f_sub = self.font("math_mono", max(12, int(px * 0.62)))
        cw = f.getlength(base_ch)
        d.text((x, y), base_ch, font=f, fill=fill)
        cx = x + cw * 0.50
        top_y = y - px * 0.08
        d.line(
            [(cx - cw * 0.34, top_y + px * 0.14), (cx, top_y), (cx + cw * 0.34, top_y + px * 0.14)],
            fill=fill,
            width=max(2, px // 14),
        )
        if sub_ch:
            sub_x = x + cw - 1
            d.text((sub_x, y + px * 0.42), sub_ch, font=f_sub, fill=fill)
            return sub_x + f_sub.getlength(sub_ch)
        return x + cw


def build_backdrop(width: int = W, height: int = H) -> Image.Image:
    """Create the dark emerald grid backdrop at ``width x height``."""
    base = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(base)
    for gx in range(32, width, 64):
        d.line([(gx, 24), (gx, height - 24)], fill=GRID_COL, width=1)
    for gy in range(24, height, 64):
        d.line([(24, gy), (width - 24, gy)], fill=GRID_COL, width=1)
    return base


def project_3d(
    x: float, y: float, z: float, yaw: float, cx: float, cy: float, sx: float, sy: float
) -> tuple[float, float]:
    """Simple orthographic 3D projection matching the Cogitator wireframe viewport."""
    ca, sa = math.cos(yaw), math.sin(yaw)
    rx = x * ca - y * sa
    ry = x * sa + y * ca
    return cx + rx * sx, cy + ry * sy * 0.50 - z * sy * 0.46


def draw_header(
    d: ImageDraw.ImageDraw,
    books: FontBook,
    kicker: str,
    title: str,
    status: str,
    *,
    is_fault: bool = False,
    is_warn: bool = False,
) -> None:
    """Render bezel-safe header + divider line above the formula bar."""
    st_col = RED if is_fault else (AMBER_HOT if is_warn else BRIGHT)
    books.draw_rich(d, (SAFE_TOP_INDENT, 62), kicker, "mono", "math_mono", 25, AMBER)
    st_w = books.measure_rich(status, "mono", "math_mono", 25)
    if is_fault:
        d.rounded_rectangle(
            [W - SAFE_TOP_INDENT - st_w - 18, 56, W - SAFE_TOP_INDENT + 10, 92],
            radius=6,
            fill=RED_DARK,
            outline=RED,
            width=2,
        )
    books.draw_rich(d, (W - SAFE_TOP_INDENT - st_w, 62), status, "mono", "math_mono", 25, st_col)
    books.draw_rich(d, (SAFE_TOP_INDENT, 96), title, "cinzel", "math_sans", 31, CORE)
    d.line(
        [(SAFE_TOP_INDENT, 136), (W - SAFE_TOP_INDENT, 136)],
        fill=st_col if is_fault else MID,
        width=2,
    )


def draw_watch_rows(
    d: ImageDraw.ImageDraw,
    books: FontBook,
    title: str,
    rows: list[tuple[str, str, tuple[int, int, int]]],
    *,
    is_fault: bool = False,
    is_warn: bool = False,
) -> None:
    """Draw the right-hand register watch pane in safe CRT bounds."""
    wx0, wy0, wx1, wy1 = 1024, 240, W - SAFE_SIDE_PAD, 836
    border_col = RED if is_fault else (AMBER_HOT if is_warn else BRIGHT)
    d.rounded_rectangle(
        [wx0, wy0, wx1, wy1],
        radius=10,
        fill=(18, 12, 12) if is_fault else (8, 28, 16),
        outline=border_col,
        width=4 if is_fault else 2,
    )
    hdr_bg = RED_DARK if is_fault else ((56, 36, 8) if is_warn else (12, 46, 24))
    d.rounded_rectangle([wx0 + 4, wy0 + 4, wx1 - 4, wy0 + 52], radius=8, fill=hdr_bg)
    books.draw_rich(d, (wx0 + 18, wy0 + 13), title, "mono", "math_mono", 25, border_col)

    y = wy0 + 66
    row_h = 64
    for label, val, col in rows[:8]:
        books.draw_rich(d, (wx0 + 18, y), label, "mono", "math_mono", 24, MID)
        books.draw_rich(d, (wx0 + 18, y + 26), val, "mono", "math_mono", 28, col)
        d.line([(wx0 + 16, y + row_h - 4), (wx1 - 16, y + row_h - 4)], fill=GRID_COL, width=1)
        y += row_h


def draw_invariant_banner(
    d: ImageDraw.ImageDraw,
    books: FontBook,
    text: str,
    *,
    accent: tuple[int, int, int] = BRIGHT,
    is_fault: bool = False,
) -> None:
    """Draw the pinned plain-language mathematical mechanism box above the vox grille."""
    bx0, by0, bx1, by1 = SAFE_SIDE_PAD, 854, W - SAFE_SIDE_PAD, SAFE_BOTTOM_Y
    d.rounded_rectangle(
        [bx0, by0, bx1, by1],
        radius=10,
        fill=(24, 12, 12) if is_fault else (10, 34, 18),
        outline=accent,
        width=3,
    )
    books.draw_rich(
        d, (bx0 + 22, by0 + 16), "// PINNED MATHEMATICAL MECHANISM", "mono", "math_mono", 24, AMBER
    )
    books.draw_rich(d, (bx0 + 22, by0 + 54), text, "spectral", "math_sans", 30, BONE)


def render_standby_glass(out_path: Path) -> Path:
    """Render the default Cogitator Primus calibration/standby CRT plate."""
    books = FontBook()
    img = build_backdrop()
    d = ImageDraw.Draw(img)
    draw_header(
        d,
        books,
        "// COGITATOR PRIMUS · STAGE CALIBRATION",
        "HESSIAN & OPERATOR SURFACE",
        "[STANDBY] READY",
    )
    # Left wireframe viewport
    vx0, vy0, vx1, vy1 = SAFE_SIDE_PAD, 240, 1004, 836
    d.rounded_rectangle(
        [vx0, vy0, vx1, vy1], radius=10, fill=(6, 20, 12), outline=MID, width=2
    )
    books.draw_rich(
        d, (vx0 + 18, vy0 + 14), "LOSS MANIFOLD  L(θ₁, θ₂)", "mono", "math_mono", 24, AMBER
    )
    cx, cy, sx, sy = (vx0 + vx1) * 0.5, (vy0 + vy1) * 0.5 + 30, 130.0, 95.0
    yaw = 0.56
    n = 11
    vals = [-1.6 + 3.2 * i / (n - 1) for i in range(n)]
    for i in range(n):
        pts_u = []
        pts_v = []
        for j in range(n):
            x, y = vals[i], vals[j]
            z = 0.14 * x * x + 0.55 * y * y - 0.65
            pts_u.append(project_3d(x, y, z, yaw, cx, cy, sx, sy))
            x2, y2 = vals[j], vals[i]
            z2 = 0.14 * x2 * x2 + 0.55 * y2 * y2 - 0.65
            pts_v.append(project_3d(x2, y2, z2, yaw, cx, cy, sx, sy))
        d.line(pts_u, fill=DIM, width=2)
        d.line(pts_v, fill=BRIGHT if i % 2 == 0 else MID, width=3 if i % 2 == 0 else 2)
    origin = project_3d(0.0, 0.0, -0.65, yaw, cx, cy, sx, sy)
    d.ellipse([origin[0] - 6, origin[1] - 6, origin[0] + 6, origin[1] + 6], fill=CORE)

    draw_watch_rows(
        d,
        books,
        "REGISTER WATCH",
        [
            ("CURVATURE κ = λ₁/λ₂", "48.0 : 1", CORE),
            ("STEP RATE η", "0.140", BRIGHT),
            ("MOMENTUM β₁ / β₂", "0.860 / 0.985", MID),
            ("WEIGHT DECAY λ", "0.045", AMBER),
            ("NORM ‖∇L‖₂", "0.000", BRIGHT),
        ],
    )
    draw_invariant_banner(
        d,
        books,
        "Deterministic Python HUD inside convex phosphor & specular glass shell.",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path
