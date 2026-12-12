"""Alpha-textured 2.5D card builder (bpy only; Blender runs this module).

1 m = 1 world unit. The plane's aspect ratio comes from the PNG's pixel size.
The pivot is a rig-percent point (x of width, y of height measured downward),
so tickets 2/3 can hang cards off exact rig points. Optional ``uv_crop`` slices
a sub-rect out of the same PNG for region cards without duplicating art.
"""

from __future__ import annotations

from pathlib import Path

try:
    import bpy
    from mathutils import Vector

    HAS_BPY = True
except ImportError:  # pytest / non-Blender import
    bpy = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]
    HAS_BPY = False


def pyramid_fill(img):
    """Push-pull fill: smooth colour diffused from opaque pixels into transparency."""
    from PIL import Image

    w, h = img.size
    if min(w, h) <= 8:
        return img
    small = img.resize((max(1, w // 2), max(1, h // 2)), Image.BOX)
    up = pyramid_fill(small).resize((w, h), Image.BILINEAR)
    return Image.alpha_composite(up, img)


def card_quad(
    height_m: float,
    origin_pct: tuple[float, float],
    uv_crop: tuple[float, float, float, float] | None = None,
    width_px: int = 1,
    height_px: int = 1,
) -> tuple[float, float, float, float, tuple[tuple[float, float], ...]]:
    """Pure geometry for an alpha card: (left, right, bottom, top, uvs).

    No bpy or Pillow required, so pivot/crop math is unit-testable. The pivot
    is ``origin_pct`` of the *full* cut-out (rig-percent y measured downward).
    Coordinates are local to the pivot: a top-edge pivot (y=0) hangs the card
    below it, a feet pivot (y=100) stands it above. Child region cards share
    that one coordinate frame via ``uv_crop``.
    """
    if height_px <= 0 or width_px <= 0:
        raise ValueError(f"invalid pixel size {width_px}x{height_px}")
    if height_m <= 0:
        raise ValueError(f"height_m must be positive, got {height_m}")
    width_m = height_m * width_px / height_px

    x0, y0, x1, y1 = uv_crop or (0.0, 0.0, 100.0, 100.0)
    if not (0 <= x0 < x1 <= 100 and 0 <= y0 < y1 <= 100):
        raise ValueError(f"uv_crop must be within 0..100 and ordered: {(x0, y0, x1, y1)}")

    px = origin_pct[0] / 100.0
    # Rig y grows downward, Blender z upward: subtract the pivot's y from the
    # region's y. y0 is the crop's top edge (largest z) in the full frame.
    top = (origin_pct[1] - y0) / 100.0 * height_m
    bottom = top - (y1 - y0) / 100.0 * height_m
    left = (x0 / 100.0 - px) * width_m
    right = left + (x1 - x0) / 100.0 * width_m

    # Mesh vertex order: bottom-left, bottom-right, top-right, top-left.
    uvs = (
        (x0 / 100.0, 1 - y1 / 100.0),
        (x1 / 100.0, 1 - y1 / 100.0),
        (x1 / 100.0, 1 - y0 / 100.0),
        (x0 / 100.0, 1 - y0 / 100.0),
    )
    return left, right, bottom, top, uvs


def _image_size(png_path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(png_path) as image:
        return image.size


def build_card(
    name: str,
    png_path: Path,
    height_m: float,
    origin_pct: tuple[float, float] = (50.0, 50.0),
    uv_crop: tuple[float, float, float, float] | None = None,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    alpha_mode: str = "BLEND",
):
    """Create an upright alpha-textured mesh card; return the Blender object.

    ``uv_crop`` is ``(x0, y0, x1, y1)`` in rig-percent units with y measured
    downward, matching the youtube-pilot warp rig JSON. ``origin_pct`` is the
    pivot point in the same units. Scale.x is always positive (never mirrored).
    """
    if not HAS_BPY:
        return None
    png_path = Path(png_path)
    width_px, height_px = _image_size(png_path)
    left, right, bottom, top, uvs = card_quad(
        height_m, origin_pct, uv_crop, width_px, height_px
    )

    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(
        [(left, 0.0, bottom), (right, 0.0, bottom), (right, 0.0, top), (left, 0.0, top)],
        [],
        [(0, 1, 2, 3)],
    )
    # UVs: Blender's v axis runs upward; rig y runs downward.
    mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        mesh.uv_layers.active.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj["slate_card"] = name

    mat = bpy.data.materials.new(f"{name}_mat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    principled = nodes.get("Principled BSDF")
    if principled is None:
        principled = nodes.new("ShaderNodeBsdfPrincipled")
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(str(png_path), check_existing=True)
    texture.interpolation = "Linear"
    links.new(texture.outputs["Color"], principled.inputs["Base Color"])
    links.new(texture.outputs["Alpha"], principled.inputs["Alpha"])
    if "Alpha" in principled.inputs:
        mat.surface_render_method = "DITHERED" if alpha_mode == "CLIP" else "BLENDED"
    mat.diffuse_color = (1.0, 1.0, 1.0, 1.0)
    mesh.materials.append(mat)
    return obj
