"""Pure-Python layer planner for Nine Mk III R045 (no bpy import).

The approved warp rig is 2D: jaw deformer is an elliptical soft weight rotated
about ``jaw_hinge`` with gain 8, clipped by the hand-read ``jaw_front`` /
``jaw_under`` lines. We keep the aired silhouette by cutting the same region
out of the PNG as a feathered card and rotating it about that hinge; the baked
jaw scroll behind the skull stays on its own card, which never moves with the
jaw. Rig-percent coordinates are x of width, y of height measured downward.
"""

from __future__ import annotations

from dataclasses import dataclass

from slate_stage.perform.channels import CHANNEL_SPECS, clamp
from slate_stage.rigs.manifest import RigManifest


@dataclass(frozen=True)
class Card:
    name: str
    uv_crop: tuple[float, float, float, float]  # x0, y0, x1, y1 in rig percent
    pivot_pct: tuple[float, float]
    feather_pct: float = 0.0


@dataclass(frozen=True)
class EmissionQuad:
    name: str
    channel: str
    polygon: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class NineLayout:
    image: str
    image_size: tuple[int, int]
    points: dict[str, tuple[float, float]]
    levels: dict[str, float]
    gain: float
    inner: float
    outer: float
    clip_lines: tuple[tuple[str, int], ...]
    jaw_card: Card
    scroll_card: Card
    skull_card: Card
    skull_cards: tuple[Card, ...]
    emission_quads: tuple[EmissionQuad, ...]


def layout_for_rig(
    rig: dict,
    image_size: tuple[int, int] = (887, 1909),
    emitter_polygons: dict[str, tuple[tuple[float, float], ...]] | None = None,
) -> NineLayout:
    """Read the approved R045 warp rig JSON into a deterministic card layout."""
    points = {name: tuple(float(v) for v in xy) for name, xy in rig["points"].items()}
    levels = {name: float(y) for name, y in rig["levels"].items()}
    deformer = next(d for d in rig["deformers"] if d["name"] == "jaw")
    hinge = points[deformer["pivot"]]
    waist = levels["waist"]
    hem = levels["hem"]
    feet = points["feet"]
    region = rig["regions"]["jaw"]
    cx, cy = region["c"]
    rx, ry = (float(v) for v in region["r"])
    # The deformer ellipse extends to cy+ry, but the baked scroll is behind
    # the skull and must not move: cap the jaw card at the waist line (51.03)
    # and keep a one-pixel-equivalent feather inside that boundary. Limit x
    # to the ellipse so the static skull layer can be tiled around the jaw.
    jaw_bottom = min(float(cy + ry), waist)
    jaw = Card(
        name="jaw",
        uv_crop=(float(cx - rx), float(cy - ry), float(cx + rx), jaw_bottom),
        pivot_pct=hinge,
        feather_pct=1.0,
    )
    jx0, jy0, jx1, jy1 = jaw.uv_crop
    overlap = 1.0  # percent: overlap feathered edges to avoid alpha seams
    skull_cards = (
        Card("skull_top", (0.0, 0.0, 100.0, jy0 + overlap), feet),
        Card("skull_left", (0.0, jy0, jx0 + overlap, jy1), feet),
        Card("skull_right", (jx1 - overlap, jy0, 100.0, jy1), feet),
        Card("skull_bottom", (0.0, jy1 - overlap, 100.0, hem), feet),
    )
    scroll = Card(
        name="scroll",
        uv_crop=(0.0, waist, 100.0, hem),
        pivot_pct=points["feet"],
    )
    skull = Card(
        name="skull",
        uv_crop=(0.0, 0.0, 100.0, hem),
        pivot_pct=points["feet"],
    )
    polygons = emitter_polygons or {}
    quads = tuple(
        EmissionQuad(
            name=name,
            channel=channel,
            polygon=tuple(tuple(float(v) for v in point) for point in polygon),
        )
        for name, (channel, polygon) in polygons.items()
    )
    return NineLayout(
        image=str(rig.get("image", "R045.png")),
        image_size=image_size,
        points=points,
        levels=levels,
        gain=float(deformer["gain"]),
        inner=float(deformer["weight"]["inner"]),
        outer=float(deformer["weight"]["outer"]),
        clip_lines=tuple(
            (str(name), int(side)) for name, side in deformer["weight"]["clip"]
        ),
        jaw_card=jaw,
        scroll_card=scroll,
        skull_card=skull,
        skull_cards=skull_cards,
        emission_quads=quads,
    )


def emission_quads(layout: NineLayout, manifest: RigManifest) -> tuple[EmissionQuad, ...]:
    """Build emission quads from the manifest's hand-placed polygons."""
    return tuple(
        EmissionQuad(
            name=emitter.name,
            channel=emitter.channel or "optic",
            polygon=tuple(tuple(float(v) for v in point) for point in emitter.polygon),
        )
        for emitter in manifest.emitters
    )


def clamp_channel(channel: str, value: float) -> float:
    """Clamp a Nine SS-PERF channel to the values documented in channels.py."""
    return clamp(channel, float(value), "nine")


def clip_line_side(
    point: tuple[float, float],
    line: tuple[tuple[float, float], tuple[float, float]],
) -> float:
    """Signed distance to a rig clip line, in rig-percent units.

    Positive is the ``+1`` side (below the line in image coordinates),
    matching youtube-pilot ``Puppet._weight``: ``(bx-ax)*(Y-ay) - (by-ay)*(X-ax)``.
    """
    (ax, ay), (bx, by) = line
    x, y = point
    import math

    length = math.hypot(bx - ax, by - ay)
    if length == 0:
        return 0.0
    return ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / length


def push_scale(value: float) -> float:
    """Uniform push scale in [1.0, 1.05]: always positive, never mirrored."""
    spec = CHANNEL_SPECS["nine"]["push"]
    return max(float(spec["min"]), min(float(spec["max"]), float(value)))


def jaw_angle_deg(openness: float, gain: float) -> float:
    """Map 0..1 jaw openness to the warp rig's gain-equivalent angle.

    ``puppet.py`` rotates the jaw clockwise in image coordinates for a
    picture-right skull, by ``param * gain`` degrees. Cards lie in Blender's
    XZ plane: viewed from the camera at -Y, clockwise is a **positive** world
    Y rotation (verified against an exaggerated +/-25 degree render). Return
    that signed angle; the exported bone mirrors it about its local X, which
    points towards -Y, hence the minus sign in ``bake``.
    """
    return clamp_channel("jaw", openness) * gain


def scroll_sway_deg(tilt_deg: float, hover: float) -> float:
    """Deterministic lagged secondary rotation of the scroll card.

    The scroll hangs below the waist, so its sway is a quarter of the tilt in
    the opposite direction plus a hover term (1 deg per unit of bob), capped
    at 1.2 deg. The quarter-weight and lag-free clamp keep it stable under a
    baked per-frame plan and never move the jaw region.
    """
    tilt = clamp_channel("tilt", tilt_deg)
    bob = clamp_channel("hover", hover)
    return max(-1.2, min(1.2, -tilt * 0.25 + bob * 1.0))


def card_world_point(
    pct: tuple[float, float],
    origin_pct: tuple[float, float],
    height_m: float,
    image_size: tuple[int, int],
) -> tuple[float, float]:
    """Rig-percent point -> card-local meters relative to a pivot (feet).

    ``build_card`` puts the card's pivot at the object's origin and lays mesh
    vertices out around it. A card at world (0, 0, 0) therefore places the
    *pivot* there, not the top-left of the PNG. Any bone or region card that
    must coincide with a point on that card has to use this feet-relative
    frame; using a top-based (100 - y) frame instead puts it a whole body
    height away and produces a visible jaw offset at rest.
    """
    width_m = height_m * image_size[0] / image_size[1]
    return (
        (pct[0] - origin_pct[0]) / 100.0 * width_m,
        (origin_pct[1] - pct[1]) / 100.0 * height_m,
    )


def bone_height_px(view: dict) -> float:
    """Rendered bone height for a view: body fraction times pixel height."""
    # R045 bone point is 49.92 % down; the bone reads at 45 % of the body
    # measurement (views.json "body" is the torso fraction, in percent).
    return float(view["body"]) / 100.0 * float(view["size"][1]) * 0.45
