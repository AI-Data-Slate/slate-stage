"""Top-down blocking view and bbox overlay, drawn with Pillow from scene data."""

from __future__ import annotations

import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from slate_stage.qa.geometry import (
    actor_boxes,
    actor_x,
    camera_basis,
)
from slate_stage.schema import Scene

COLORS = [(230, 90, 70), (70, 160, 230), (110, 200, 110), (230, 200, 70), (180, 110, 220)]
ARROW = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}
_FRAME_RE = re.compile(r"preview.*?(\d+)\.png$")


def build_blocking_image(scene: Scene, out_path: Path, size: int = 800, extent: float = 10.0):
    """Orthographic top-down view: stations, facing arrows, camera frustum.

    World x -> right, world y -> up; extent = half-width in metres.
    """
    img = Image.new("RGB", (size, size), (24, 26, 32))
    d = ImageDraw.Draw(img)
    s = size / (2 * extent)
    try:
        font = ImageFont.load_default(size=20)
        title_font = ImageFont.load_default(size=26)
    except TypeError:  # old Pillow
        font = ImageFont.load_default()
        title_font = font

    def px(x, y):
        return size / 2 + x * s, size / 2 - y * s

    for g in range(-int(extent), int(extent) + 1, 2):  # 2 m grid
        d.line([px(g, -extent), px(g, extent)], fill=(40, 44, 54))
        d.line([px(-extent, g), px(extent, g)], fill=(40, 44, 54))
    # camera frusta: one per station the program actually uses, so the
    # top-down view agrees with every cell of the contact sheet.
    from slate_stage.camera_program import camera_state_at

    reach = extent * 1.2
    used = []
    for t in (0.0, *[m.t_end for m in scene.camera_moves]):
        state = camera_state_at(scene, t)
        key = (state.position, state.rotation, state.setup_id, state.lens_mm, state.shift[0])
        if key not in used:
            used.append(key)
    for idx, (pos, rot, label, lens, shift_x) in enumerate(used):
        # frame edges sit at +-0.5 frame widths around the shifted window
        k = 36.0 / lens  # SENSOR_MM / lens
        edges = [math.atan((s * 0.5 + shift_x) * k) for s in (-1, 1)]
        _, _, fwd = camera_basis(pos, rot)
        heading = math.atan2(fwd[1], fwd[0])
        cam = px(pos[0], pos[1])
        # +x in camera space is to the right, i.e. clockwise from heading
        wedge = [cam] + [
            px(pos[0] + reach * math.cos(heading - a), pos[1] + reach * math.sin(heading - a))
            for a in edges
        ]
        shade = (50 + idx * 12, 56 + idx * 12, 40)
        d.polygon(wedge, fill=shade, outline=(160, 170, 90))
        d.ellipse([cam[0] - 8, cam[1] - 8, cam[0] + 8, cam[1] + 8], fill=(255, 255, 255))
        d.text(
            (cam[0], cam[1] + 16),
            f"cam:{label.removesuffix('_station')}",
            fill=(255, 255, 255),
            font=font,
            anchor="mm",
        )
    # actors
    for i, a in enumerate(scene.cast):
        col = COLORS[i % len(COLORS)]
        cx, cy = px(actor_x(a.facing), 0.0)
        r = 0.5 * s
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        ax, ay = ARROW[a.facing]
        tip = (cx + ax * 1.5 * s, cy - ay * 1.5 * s)
        d.line([(cx, cy), tip], fill=(255, 255, 255), width=4)
        hx, hy = ax * 0.3 * s, -ay * 0.3 * s
        d.polygon(
            [
                tip,
                (tip[0] - hx - hy * 0.6, tip[1] - hy + hx * 0.6),
                (tip[0] - hx + hy * 0.6, tip[1] - hy - hx * 0.6),
            ],
            fill=(255, 255, 255),
        )
        caption = f"{a.id} >" if a.facing == "right" else f"< {a.id}"
        d.text(
            (cx, cy + r + 26),
            caption,
            fill=(255, 255, 255),
            font=font,
            anchor="mm",
        )
        d.text(
            (cx, cy - r - 30),
            f"setup:{a.setup_id.removesuffix('_station')}",
            fill=(160, 200, 255),
            font=font,
            anchor="mm",
        )
    d.text(
        (8, 8),
        "TOP-DOWN BLOCKING (x right, y up, 1 grid = 2 m)",
        fill=(200, 200, 200),
        font=title_font,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _frame_time(src: Path, fps: int, start_s: float = 0.0) -> float:
    m = _FRAME_RE.search(src.name)
    return start_s + (int(m.group(1)) - 1) / fps if m else start_s


def build_bbox_overlays(scene: Scene, render_dir: Path, start_s: float = 0.0) -> list[Path]:
    """Draw actor boxes on every preview*.png -> bbox_overlay*.png."""
    outs = []
    for src in sorted(Path(render_dir).glob("preview*.png")):
        img = Image.open(src).convert("RGB")
        d = ImageDraw.Draw(img)
        t = _frame_time(src, scene.meta.fps, start_s)
        for i, b in enumerate(actor_boxes(scene, img.width, img.height, t)):
            col = COLORS[i % len(COLORS)]
            d.rectangle([b.x0, b.y0, b.x1, b.y1], outline=col, width=3)
            d.text((b.x0 + 4, b.y0 + 4), b.label, fill=col)
        out = src.with_name(src.name.replace("preview", "bbox_overlay", 1))
        img.save(out)
        outs.append(out)
    return outs
