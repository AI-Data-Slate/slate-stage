"""Reliquary set geometry: one camera station, punch-in optics per crop.

Pure Python (no bpy). The aired cogitator shots are 2D crops of one painting,
so the 3D equivalent is a punch-in from one station: same position and rotation
for all four cameras, a longer lens plus lens shift per crop. Every number the
set, the scenes and the QA need is derived here, never typed by hand.
"""

from __future__ import annotations

from slate_stage.camera_program import STUB_LOOKAT, STUB_Y

FRAME_W = 1920
FRAME_H = 1080
FOCAL_MM = 50.0
PLATE_W = 2752
PLATE_H = 1536
# World metres per wide-frame px at depth 0 is 0.72 / 1920 * (y + 8).
SCALE = 0.72
STATION_Z = STUB_LOOKAT[2]

STATION: dict = {
    "position": (0.0, STUB_Y, STATION_Z),
    "rotation": (90.0, 0.0, 0.0),
    "sensor_mm": 36.0,
    "sensor_fit": "HORIZONTAL",
}

# Crop boxes [x0, y0, x1, y1] in 1920x1080 frame px (aired plate crops).
BOXES: dict[str, tuple[float, float, float, float]] = {
    "cog_wide": (0.0, 0.0, 1920.0, 1080.0),
    "cog_close": (1290.0, 120.0, 1920.0, 474.375),
    "cog_gap": (1040.0, 250.0, 1520.0, 520.0),
    "cog_feed": (250.0, 150.0, 1450.0, 825.0),
}

# Layer name -> depth y (m). Stored back to front.
LAYERS: dict[str, float] = {
    "wall": 2.6,
    "housing": 1.6,
    "candles": 0.6,
    "foreground": -0.4,
}
OPAQUE_LAYERS = ("wall",)

# Glass rect on the wide frame, and the plane's depth (2 cm in front of housing).
GLASS_BOX: tuple[float, float, float, float] = (314.0, 206.0, 1084.0, 790.0)
GLASS_Y = LAYERS["housing"] - 0.02


def optics_for_box(box) -> dict:
    """Lens and lens shift that reproduce the frame crop ``box``."""
    x0, y0, x1, y1 = box
    w = x1 - x0
    return {
        "lens_mm": FOCAL_MM * FRAME_W / w,
        "shift": (
            ((x0 + x1) / 2 - FRAME_W / 2) / w,
            (FRAME_H / 2 - (y0 + y1) / 2) / w,
        ),
    }


def camera_for(camera_id: str) -> dict:
    """Position, rotation, lens_mm, shift and crop box of one set camera."""
    box = BOXES[camera_id]
    out = optics_for_box(box)
    out.update(
        camera_id=camera_id,
        position=STATION["position"],
        rotation=STATION["rotation"],
        box=box,
    )
    return out


def _px_to_m(y_m: float) -> float:
    return SCALE * (y_m + 8.0) / FRAME_W


def frame_to_world(px: float, py: float, y_m: float) -> tuple[float, float, float]:
    """World point on the plane at depth ``y_m`` seen at wide-frame px ``(px, py)``."""
    s = _px_to_m(y_m)
    return ((px - FRAME_W / 2) * s, y_m, STATION_Z + (FRAME_H / 2 - py) * s)


def frame_h_m_at(camera_id: str, y_m: float) -> float:
    """World metres spanned by the full frame height of ``camera_id`` at depth ``y_m``.

    The wide frame is ``SCALE * (y + 8)`` m wide and ``FRAME_H / FRAME_W`` as tall; a
    punch-in crop narrows it by ``crop_w / FRAME_W``. Use the actor's own ``y_m`` so
    ``frame_to_world`` and the card scale stay locked to the same plane.
    """
    x0, _, x1, _ = BOXES[camera_id]
    return SCALE * (y_m + 8.0) * (FRAME_H / FRAME_W) * ((x1 - x0) / FRAME_W)


def layer_card(name: str) -> dict:
    """Upright card centred on the station axis that fills the wide frame."""
    y = LAYERS[name]
    width = SCALE * (y + 8.0)
    height = width * PLATE_H / PLATE_W
    top = STATION_Z + width * FRAME_H / FRAME_W / 2
    return {
        "name": name,
        "y": y,
        "width": width,
        "height": height,
        "top_z": top,
        "bottom_z": top - height,
        "center_z": top - height / 2,
        "opaque": name in OPAQUE_LAYERS,
    }


def glass_rect_world() -> dict:
    """Glass plane extent in world metres at ``GLASS_Y``."""
    x0, y0, x1, y1 = GLASS_BOX
    left, _, top = frame_to_world(x0, y0, GLASS_Y)
    right, _, bottom = frame_to_world(x1, y1, GLASS_Y)
    return {"y": GLASS_Y, "x": (left, right), "z": (bottom, top)}


# --- 9:16 Shorts portrait -----------------------------------------------------------------------
# The portrait frame is a full-height 9:16 crop of the same plate (same station, same cards), so
# ``reliquary_v1`` art is reused as is. It is centred on the glass; the glass itself is re-placed
# in the upper part of the portrait frame, inside the Shorts safe margins, and is drawn by the
# portrait glass plane (not by the painted glass of the housing).
PORTRAIT_W = 1080
PORTRAIT_H = 1920
PORTRAIT_K = PORTRAIT_H / FRAME_H  # portrait px per wide-frame px
PORTRAIT_CROP_W = PORTRAIT_W / PORTRAIT_K  # wide px spanned by the portrait frame width
_GLASS_CX = (GLASS_BOX[0] + GLASS_BOX[2]) / 2
PORTRAIT_CROP: tuple[float, float, float, float] = (
    _GLASS_CX - PORTRAIT_CROP_W / 2, 0.0, _GLASS_CX + PORTRAIT_CROP_W / 2, float(FRAME_H),
)  # fmt: skip
# Glass rect in portrait px: 852x712 art aspect, inside left .05 / right .14 / top .08 safe margins.
PORTRAIT_GLASS_BOX: tuple[float, float, float, float] = (
    60.0,
    170.0,
    920.0,
    170.0 + 860 * 712 / 852,
)


def portrait_camera() -> dict:
    """Station camera for the portrait frame (render at 1080x1920, horizontal sensor fit)."""
    out = optics_for_box(PORTRAIT_CROP)
    out.update(
        camera_id="portrait", position=STATION["position"], rotation=STATION["rotation"],
        box=PORTRAIT_CROP,
    )  # fmt: skip
    return out


def portrait_frame_to_world(px: float, py: float, y_m: float) -> tuple[float, float, float]:
    """World point on the plane at depth ``y_m`` seen at portrait-frame px ``(px, py)``."""
    return frame_to_world(PORTRAIT_CROP[0] + px / PORTRAIT_K, py / PORTRAIT_K, y_m)


def wide_to_portrait_world(px: float, py: float, y_m: float) -> tuple[float, float, float]:
    """World point of a wide-frame art/``art_ref`` px (flames, props): the plate is shared, so this
    is ``frame_to_world``; it is the single entry point portrait builders use for such anchors."""
    return frame_to_world(px, py, y_m)


def portrait_layer_card(name: str) -> dict:
    """Layer cards are the wide ones (they cover the crop); adds the crop for the QA."""
    return {**layer_card(name), "portrait_crop": PORTRAIT_CROP}


def portrait_glass_rect_in_frame() -> tuple[int, int, int, int]:
    """Portrait glass rect in 1080x1920 frame px (rounded outward), for QA and safe boxes."""
    x0, y0, x1, y1 = PORTRAIT_GLASS_BOX
    return (int(x0), int(y0), -int(-x1 // 1), -int(-y1 // 1))


def portrait_glass_rect_world() -> dict:
    """Portrait glass plane extent in world metres at ``GLASS_Y``."""
    x0, y0, x1, y1 = PORTRAIT_GLASS_BOX
    left, _, top = portrait_frame_to_world(x0, y0, GLASS_Y)
    right, _, bottom = portrait_frame_to_world(x1, y1, GLASS_Y)
    return {"y": GLASS_Y, "x": (left, right), "z": (bottom, top)}
