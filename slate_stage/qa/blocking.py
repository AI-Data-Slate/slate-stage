"""Top-down blocking view and bbox overlay, drawn with Pillow from scene data."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

from slate_stage.qa.geometry import (
    actor_boxes,
    actor_x,
    camera_basis,
    camera_pose,
    hfov_deg,
)
from slate_stage.schema import Scene

COLORS = [(230, 90, 70), (70, 160, 230), (110, 200, 110), (230, 200, 70), (180, 110, 220)]
ARROW = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}


def build_blocking_image(scene: Scene, out_path: Path, size: int = 800, extent: float = 10.0):
    """Orthographic top-down view: stations, facing arrows, camera frustum.

    World x -> right, world y -> up; extent = half-width in metres.
    """
    img = Image.new("RGB", (size, size), (24, 26, 32))
    d = ImageDraw.Draw(img)
    s = size / (2 * extent)

    def px(x, y):
        return size / 2 + x * s, size / 2 - y * s

    for g in range(-int(extent), int(extent) + 1, 2):  # 2 m grid
        d.line([px(g, -extent), px(g, extent)], fill=(40, 44, 54))
        d.line([px(-extent, g), px(extent, g)], fill=(40, 44, 54))
    # camera frustum wedge
    pos, rot = camera_pose(scene)
    _, _, fwd = camera_basis(pos, rot)
    heading = math.atan2(fwd[1], fwd[0])
    half = math.radians(hfov_deg() / 2)
    reach = extent * 1.2
    cam = px(pos[0], pos[1])
    wedge = [cam] + [
        px(pos[0] + reach * math.cos(heading + a), pos[1] + reach * math.sin(heading + a))
        for a in (-half, half)
    ]
    d.polygon(wedge, fill=(50, 56, 40), outline=(160, 170, 90))
    d.ellipse([cam[0] - 8, cam[1] - 8, cam[0] + 8, cam[1] + 8], fill=(255, 255, 255))
    d.text((cam[0] + 12, cam[1] - 6), "camera", fill=(255, 255, 255))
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
        d.text(
            (cx - r, cy + r + 4), f"{a.id} [{a.setup_id}] facing {a.facing}", fill=(255, 255, 255)
        )
    # setup labels
    for st in scene.setups:
        x, y = px(st.camera_pos[0], st.camera_pos[1])
        d.text((x + 6, y + 6), f"setup:{st.id}", fill=(160, 200, 255))
    d.text((8, 8), "TOP-DOWN BLOCKING (x right, y up, 1 grid = 2 m)", fill=(200, 200, 200))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def build_bbox_overlays(scene: Scene, render_dir: Path) -> list[Path]:
    """Draw actor boxes on every preview*.png -> bbox_overlay*.png."""
    outs = []
    for src in sorted(Path(render_dir).glob("preview*.png")):
        img = Image.open(src).convert("RGB")
        d = ImageDraw.Draw(img)
        for i, b in enumerate(actor_boxes(scene, img.width, img.height)):
            col = COLORS[i % len(COLORS)]
            d.rectangle([b.x0, b.y0, b.x1, b.y1], outline=col, width=3)
            d.text((b.x0 + 4, b.y0 + 4), b.label, fill=col)
        out = src.with_name(src.name.replace("preview", "bbox_overlay", 1))
        img.save(out)
        outs.append(out)
    return outs
