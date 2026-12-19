"""Off-axis sanity sheet: three diagnostic views that expose what the show camera hides.

``render_sheet`` renders an elevated 3/4 view, the opposite side and the rear of the set
with Workbench, then stitches them into ``off_axis_sheet.png`` (one phone-width column,
a large caption strip per view). Floating geometry and missing backs show up here.

The view maths and the sheet stitching are pure Python (Pillow only); only
``render_sheet`` needs Blender. The original camera, engine and output settings are
restored afterwards, also on failure.
"""

from __future__ import annotations

import math
from pathlib import Path

try:
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    HAS_BPY = True
except ImportError:  # plain Python (pytest, CI lint)
    bpy = None
    Vector = None
    HAS_BPY = False

TILE_W, TILE_H = 640, 360
CAPTION_H = 56
LENS_MM = 24.0
SENSOR_MM = 36.0
# (name, azimuth offset from the show camera in degrees, elevation in degrees)
VIEW_SPECS = (
    ("three_quarter_high", 45.0, 35.0),
    ("opposite_side", -90.0, 10.0),
    ("rear", 180.0, 10.0),
)


def framing_distance(radius: float, lens_mm: float = LENS_MM, sensor_mm: float = SENSOR_MM):
    """Distance at which a sphere of ``radius`` fills the frame width, with 20% margin."""
    half_fov = math.atan(sensor_mm / (2.0 * lens_mm))
    return 1.2 * max(radius, 0.5) / math.sin(half_fov)


def compute_views(center, radius: float, show_cam_pos=None) -> list[dict]:
    """Deterministic ``{name, position, target}`` views around ``center``.

    Azimuths are relative to the direction from ``center`` to the show camera (``-Y`` when
    that is unknown or vertical), so view 1 is a front 3/4, view 2 the other flank and
    view 3 the back of the set.
    """
    cx, cy, cz = (float(c) for c in center)
    base = math.atan2(-1.0, 0.0)  # -Y
    if show_cam_pos is not None:
        dx, dy = float(show_cam_pos[0]) - cx, float(show_cam_pos[1]) - cy
        if math.hypot(dx, dy) > 1e-6:
            base = math.atan2(dy, dx)
    dist = framing_distance(radius)
    views = []
    for name, az_deg, el_deg in VIEW_SPECS:
        az, el = base + math.radians(az_deg), math.radians(el_deg)
        pos = (
            cx + dist * math.cos(el) * math.cos(az),
            cy + dist * math.cos(el) * math.sin(az),
            cz + dist * math.sin(el),
        )
        views.append({"name": name, "position": pos, "target": (cx, cy, cz)})
    return views


def caption(name: str) -> str:
    """Phone-legible caption for a view name."""
    return name.replace("_", " ").upper()


def build_sheet(tiles: list[tuple[str, Path]], out_path: Path) -> Path:
    """Stack ``(view_name, png_path)`` tiles into one captioned sheet at ``out_path``."""
    from PIL import Image, ImageDraw, ImageFont

    if not tiles:
        raise ValueError("no tiles to assemble")
    try:
        font = ImageFont.load_default(size=32)
    except TypeError:  # old Pillow
        font = ImageFont.load_default()
    cell_h = TILE_H + CAPTION_H
    sheet = Image.new("RGB", (TILE_W, cell_h * len(tiles)), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (name, path) in enumerate(tiles):
        with Image.open(path) as img:
            sheet.paste(img.convert("RGB").resize((TILE_W, TILE_H)), (0, i * cell_h))
        draw.text((12, i * cell_h + TILE_H + CAPTION_H // 2), caption(name), fill=(255, 255, 255),
                  font=font, anchor="lm")  # fmt: skip
    sheet.save(out_path)
    return out_path


def scene_bounds():
    """``(center, radius)`` of the renderable geometry in the current scene."""
    pts = [
        obj.matrix_world @ Vector(c)
        for obj in bpy.data.objects
        if obj.type == "MESH" and not obj.hide_render
        for c in obj.bound_box
    ]
    if not pts:
        raise RuntimeError("off-axis sheet: no renderable geometry in the scene")
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    center = [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
    radius = 0.5 * math.dist(lo, hi)
    return center, radius


def _aim(cam, target) -> None:
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_sheet(out_dir) -> Path:
    """Render the three views and write ``out_dir/off_axis_sheet.png``."""
    if not HAS_BPY:
        raise RuntimeError("off_axis.render_sheet needs Blender (bpy)")
    out_dir = Path(out_dir)
    scene = bpy.context.scene
    render, shading = scene.render, scene.display.shading
    saved = {
        "camera": scene.camera,
        "engine": render.engine,
        "filepath": render.filepath,
        "res": (render.resolution_x, render.resolution_y, render.resolution_percentage),
        "light": shading.light,
        "color_type": shading.color_type,
    }
    show_pos = scene.camera.matrix_world.translation if scene.camera else None
    center, radius = scene_bounds()
    cam_data = bpy.data.cameras.new("OffAxisCam")
    cam_data.lens, cam_data.sensor_width = LENS_MM, SENSOR_MM
    cam_obj = bpy.data.objects.new("OffAxisCam", cam_data)
    scene.collection.objects.link(cam_obj)
    tiles: list[tuple[str, Path]] = []
    try:
        render.engine = "BLENDER_WORKBENCH"
        shading.light, shading.color_type = "STUDIO", "TEXTURE"
        render.resolution_x, render.resolution_y, render.resolution_percentage = TILE_W, TILE_H, 100
        scene.camera = cam_obj
        for view in compute_views(center, radius, show_pos):
            cam_obj.location = view["position"]
            _aim(cam_obj, view["target"])
            path = out_dir / f"off_axis_{view['name']}.png"
            render.filepath = str(path)
            status = bpy.ops.render.render(write_still=True)
            if status is not None and "FINISHED" not in status:
                raise RuntimeError(f"off-axis render did not finish ({sorted(status)})")
            tiles.append((view["name"], path))
        sheet = build_sheet(tiles, out_dir / "off_axis_sheet.png")
    finally:
        scene.camera = saved["camera"]
        render.engine, render.filepath = saved["engine"], saved["filepath"]
        render.resolution_x, render.resolution_y, render.resolution_percentage = saved["res"]
        shading.light, shading.color_type = saved["light"], saved["color_type"]
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        bpy.data.cameras.remove(cam_data)
    for _, path in tiles:  # the sheet is the artifact; per-view tiles are scratch
        path.unlink(missing_ok=True)
    print(f"Off-axis sheet written to {sheet}")
    return sheet
