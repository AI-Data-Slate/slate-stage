"""Cogitator Primus math-video stage geometry & layer cutting (pure Python + Pillow, no bpy).

Derives every world dimension, depth card, convex CRT surface, and dolly-in camera
preset from the 2752x1536 Cogitator Primus plate and a 75 mm horizontal-fit camera.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

    from slate_stage.sets.manifest import Masks, SetManifest

PLATE_W = 2752
PLATE_H = 1536
FRAME_W = 1920
FRAME_H = 1080
LENS_MM = 75.0
SENSOR_MM = 36.0
FRUSTUM_K = SENSOR_MM / LENS_MM  # 0.48

STATION_Y = -5.567
STATION_Z = 0.0
STATION_ROT = (90.0, 0.0, 0.0)

# Back to front (metres along world Y)
LAYERS: dict[str, float] = {
    "wall": 1.00,
    "housing": 0.00,
    "vox": -0.14,
    "candles": -0.45,
}
OPAQUE_LAYERS = ("wall",)

# CRT opening in 2752x1536 plate pixels
CRT_BOX: tuple[float, float, float, float] = (855.0, 285.0, 1895.0, 1120.0)
CRT_CUTOUT: tuple[float, float, float, float, float] = (1376.0, 710.0, 514.0, 418.0, 5.2)
CRT_Y_PHOSPHOR = 0.055
CRT_BULGE_PHOSPHOR = 0.030
CRT_Y_GLASS = 0.047
CRT_BULGE_GLASS = 0.032

# Camera presets (explicit non-zero rotation so camera_program uses position verbatim)
CAMERAS: dict[str, dict] = {
    "primus_wide": {
        "position": (0.0, STATION_Y, STATION_Z),
        "rotation": STATION_ROT,
        "lens_mm": LENS_MM,
        "shift": (0.0, 0.0),
        "fstop": 8.0,
        "focus_m": 5.567,
        "framing": "wide",
    },
    "primus_glass": {
        "position": (0.0, -3.35, 0.056),
        "rotation": STATION_ROT,
        "lens_mm": LENS_MM,
        "shift": (0.0, 0.0),
        "fstop": 5.4,
        "focus_m": 3.335,
        "framing": "medium",
    },
    "primus_macro": {
        "position": (0.0, -2.62, 0.116),
        "rotation": STATION_ROT,
        "lens_mm": LENS_MM,
        "shift": (0.0, 0.0),
        "fstop": 4.8,
        "focus_m": 2.605,
        "framing": "closeup",
    },
}


def camera_for(camera_id: str) -> dict:
    """Return camera optics and transform for one Primus preset."""
    if camera_id not in CAMERAS:
        raise KeyError(f"unknown primus camera {camera_id!r}; expected {sorted(CAMERAS)}")
    out = dict(CAMERAS[camera_id])
    out["camera_id"] = camera_id
    return out


# --- v2: 5440x3060 (16:9) chassis with a 16:10 CRT glass; boxes are rig.json
# frame pixels (1920x1080) scaled to the plate.
V2_PLATE_W = 5440
V2_PLATE_H = 3060
_V2_K = V2_PLATE_W / 1920.0


def _v2(*box: float) -> tuple[float, ...]:
    return tuple(v * _V2_K for v in box)


V2_CRT_HOLE = _v2(413, 160, 1506, 831)  # rig.json crt_visible_inner_glass
V2_CRT_RADIUS = 40 * _V2_K
# The domes sit behind the hole (y=0); overscan so no gap shows at the rim from any station.
V2_CRT_BOX = _v2(400, 150, 1519, 841)

V2_CAMERAS: dict[str, dict] = {
    "primus_wide": CAMERAS["primus_wide"],
    "primus_glass": {**CAMERAS["primus_glass"], "position": (0.0, -3.66, 0.062),
                     "focus_m": 3.66},
}


def card_dims_at(y_m: float, plate=(PLATE_W, PLATE_H)) -> tuple[float, float]:
    """World (width, height) in metres for a plate card at depth ``y_m``."""
    d = y_m - STATION_Y
    width = FRUSTUM_K * d
    height = width * (plate[1] / float(plate[0]))
    return width, height


def px_to_world(
    px: float, py: float, y_m: float, plate=(PLATE_W, PLATE_H)
) -> tuple[float, float, float]:
    """Map plate pixel ``(px, py)`` at depth ``y_m`` into world ``(x, y, z)`` metres."""
    width, _ = card_dims_at(y_m, plate)
    scale = width / float(plate[0])
    return ((px - plate[0] / 2.0) * scale, y_m, (plate[1] / 2.0 - py) * scale)


def convex_crt_mesh_data(
    px_box: tuple[float, float, float, float],
    y_edge: float,
    bulge_m: float,
    nx: int = 32,
    ny: int = 24,
    plate=(PLATE_W, PLATE_H),
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int, int]],
    list[tuple[float, float]],
]:
    """Compute vertices, quad faces, and UVs for a 3D convex CRT dome bulging toward -Y."""
    x0, y0, x1, y1 = px_box
    p_tl = px_to_world(x0, y0, y_edge, plate)
    p_br = px_to_world(x1, y1, y_edge, plate)

    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    for j in range(ny + 1):
        v = j / float(ny)
        z = p_br[2] + v * (p_tl[2] - p_br[2])
        vc = 2.0 * v - 1.0
        for i in range(nx + 1):
            u = i / float(nx)
            x = p_tl[0] + u * (p_br[0] - p_tl[0])
            uc = 2.0 * u - 1.0
            dome = max(0.0, 1.0 - 0.72 * (uc * uc + vc * vc))
            y = y_edge - bulge_m * dome
            verts.append((x, y, z))
            uvs.append((u, v))

    faces: list[tuple[int, int, int, int]] = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            a = j * stride + i
            b = a + 1
            c = b + stride
            d = a + stride
            faces.append((a, b, c, d))
    return verts, faces, uvs


def superellipse_hole_mask(
    size: tuple[int, int],
    cx: float | None = None,
    cy: float | None = None,
    rx: float | None = None,
    ry: float | None = None,
    power: float = 5.2,
) -> Image.Image:
    """Return an 'L' mask (255 inside CRT opening, 0 outside) with a smooth 6 px feather."""
    from PIL import Image

    w, h = size
    sx = w / float(PLATE_W)
    sy = h / float(PLATE_H)
    dcx, dcy, drx, dry, dp = CRT_CUTOUT
    cx = dcx * sx if cx is None else cx
    cy = dcy * sy if cy is None else cy
    rx = drx * sx if rx is None else rx
    ry = dry * sy if ry is None else ry
    power = power if power else dp

    feather_scale = min(rx, ry) / 6.0
    pad = int(max(8.0, 8.0 * max(sx, sy)))
    x0 = max(0, int(cx - rx) - pad)
    x1 = min(w, int(cx + rx) + pad + 1)
    y0 = max(0, int(cy - ry) - pad)
    y1 = min(h, int(cy + ry) + pad + 1)

    ax_pow = [((abs(x - cx) / rx) ** power) for x in range(x0, x1)]
    inv_p = 1.0 / power
    buf = bytearray(w * h)
    for y in range(y0, y1):
        yp = (abs(y - cy) / ry) ** power
        row_off = y * w + x0
        for idx, xp in enumerate(ax_pow):
            d = (xp + yp) ** inv_p
            if d < 1.0:
                val = (1.0 - d) * feather_scale
                buf[row_off + idx] = 255 if val >= 1.0 else int(val * 255.0)
    return Image.frombytes("L", (w, h), bytes(buf))


def cut_primus_layers(
    plate: Image.Image, manifest: SetManifest, masks: Masks
) -> dict[str, Image.Image]:
    """Slice ``plate_primus.png`` into wall, housing (CRT punched out), vox, and candles."""
    from PIL import Image, ImageChops

    from slate_stage.sets.manifest import layer_mask

    rgb = plate.convert("RGB")
    w, h = rgb.size
    crt_hole = superellipse_hole_mask((w, h))

    vox_mask = layer_mask((w, h), masks.polygons("vox"))
    candles_mask = layer_mask((w, h), masks.polygons("candles"))
    housing_outer = layer_mask((w, h), masks.polygons("housing"))

    # housing = housing_outer * (1 - crt_hole) * (1 - 0.85 * vox_mask)
    not_crt = ImageChops.invert(crt_hole)
    vox_keep = vox_mask.point(lambda p: int(255 - 0.85 * p))
    housing_alpha = ImageChops.multiply(ImageChops.multiply(housing_outer, not_crt), vox_keep)

    # wall = plate with CRT interior darkened to 15% so zero stray color bleeds through
    dark_wall = rgb.point(lambda p: int(p * 0.15))
    wall_rgb = Image.composite(dark_wall, rgb, crt_hole)
    wall = wall_rgb.convert("RGBA")

    def _with_alpha(alpha_img: Image.Image) -> Image.Image:
        out = rgb.convert("RGBA")
        out.putalpha(alpha_img)
        return out

    layers = {
        "wall": wall,
        "housing": _with_alpha(housing_alpha),
        "vox": _with_alpha(vox_mask),
        "candles": _with_alpha(candles_mask),
    }
    return {name: layers[name] for name in manifest.layers}


def cut_primus_v2_layers(
    plate: Image.Image, manifest: SetManifest, masks: Masks
) -> dict[str, Image.Image]:
    """v2 plate into wall, housing (rounded CRT hole punched out) and vox. Candles stay in the wall:
    a separate card shows a hard glow edge."""
    from PIL import Image, ImageChops, ImageDraw

    from slate_stage.sets.manifest import layer_mask

    rgb = plate.convert("RGB")
    w, h = rgb.size
    k = w / float(V2_PLATE_W)
    hole = Image.new("L", (w, h), 0)
    ImageDraw.Draw(hole).rounded_rectangle(
        [v * k for v in V2_CRT_HOLE], radius=V2_CRT_RADIUS * k, fill=255
    )
    vox = layer_mask((w, h), masks.polygons("vox"))
    housing = ImageChops.multiply(
        layer_mask((w, h), masks.polygons("housing")), ImageChops.invert(hole)
    )
    wall = Image.composite(rgb.point(lambda p: int(p * 0.15)), rgb, hole).convert("RGBA")

    def _with_alpha(alpha: Image.Image) -> Image.Image:
        out = rgb.convert("RGBA")
        out.putalpha(alpha)
        return out

    layers = {"wall": wall, "housing": _with_alpha(housing), "vox": _with_alpha(vox)}
    return {name: layers[name] for name in manifest.layers}


def resolve_plate_path(repo_root: Path, source_root: Path) -> Path:
    """Resolve the Primus plate relative to ``source_root``."""
    return Path(source_root) / "assets" / "cogitator_primus" / "plate_primus.png"
