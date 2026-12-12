"""Pure-Python layout planner for Ferrum's 2.5D cut-out rig.

No bpy import: this module turns the approved youtube-pilot warp-rig JSON into
UV sub-rects, pivots and z-orders for the Blender-side card builder, plus a
channel->bone transform plan clamped against ``slate_stage.perform.channels``.
Both ``staff`` and ``nostaff`` variants use the same planner; nostaff simply
has no staff cards.

Coordinates are rig percentages (x of width, y of height measured downward),
matching ``blender/rigs/cards.py``. Region cards extend past their ellipse by
``FEATHER_PCT`` so seams between overlapping alpha cards stay hidden at rest.
"""

from __future__ import annotations

from dataclasses import dataclass

from slate_stage.perform.channels import CHANNEL_SPECS, clamp

STAFF_POLE_TOP_PCT = 4.0  # candle head sits ~5.5% from the frame top
STAFF_POLE_LEFT_PCT = 15.0  # pole leans left of the hand joint up to the candle
STAFF_POLE_RIGHT_PCT = 3.2  # ferrule width right of staff_butt
FEATHER_PCT = 1.5  # percent of cut-out added around each region's ellipse/box

# Draw order: body first, moving limbs in front, emission overlays last.
_Z_BASE = 0
_Z_ORDER = (
    "body",
    "servo_upper",
    "servo_lower",
    "staff",
    "head",
    "candle",
    "flame",
    "monocle_iris",
    "monocle_lid",
    "grille",
)


@dataclass(frozen=True)
class Card:
    """One alpha-textured region card cut from the same source PNG."""

    name: str
    crop: tuple[float, float, float, float]  # x0, y0, x1, y1 in rig percent
    pivot_name: str
    z_order: int
    channel: str | None = None


@dataclass(frozen=True)
class Bone:
    """One moving bone in the card plane, named for its source rig point."""

    name: str
    pivot: tuple[float, float]
    parent: str | None = None


@dataclass(frozen=True)
class FerrumLayout:
    """Complete plan for one variant of the Ferrum rig."""

    variant: str
    cards: tuple[Card, ...]
    bones: tuple[Bone, ...]
    pivots: dict[str, tuple[float, float]]
    hem_level: float
    shoulder_level: float
    waist_level: float
    rig: dict

    def card(self, name: str) -> Card:
        for card in self.cards:
            if card.name == name:
                return card
        raise KeyError(f"no Ferrum card named {name!r} in variant {self.variant!r}")


def _point(rig: dict, name: str) -> tuple[float, float]:
    value = rig["points"][name]
    return (float(value[0]), float(value[1]))


def _ellipse_crop(rig: dict, region: str) -> tuple[float, float, float, float]:
    """Sub-rect covering an ellipse plus a feathered overlap margin."""
    data = rig["regions"][region]
    cx, cy = (float(v) for v in data["c"])
    rx, ry = (float(v) for v in data["r"])
    margin = FEATHER_PCT
    return (
        max(0.0, cx - rx - margin),
        max(0.0, cy - ry - margin),
        min(100.0, cx + rx + margin),
        min(100.0, cy + ry + margin),
    )


def _box_crop(rig: dict, box: str) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = (float(v) for v in rig["boxes"][box])
    return (
        max(0.0, x0 - FEATHER_PCT),
        max(0.0, y0 - FEATHER_PCT),
        min(100.0, x1 + FEATHER_PCT),
        min(100.0, y1 + FEATHER_PCT),
    )


def _monocle_crop(rig: dict) -> tuple[float, float, float, float]:
    """Iris/lid overlays share a sub-rect around the monocle point."""
    cx, cy = _point(rig, "monocle")
    radius = float(rig.get("sizes", {}).get("monocle_rim", 2.54)) / 2
    extent = radius + FEATHER_PCT
    return (
        max(0.0, cx - extent),
        max(0.0, cy - extent),
        min(100.0, cx + extent),
        min(100.0, cy + extent),
    )


def _chain_bounds(rig: dict, chain: str, radius_pct: float) -> tuple[float, float, float, float]:
    """Sub-rect covering a chain of rig points plus a radius."""
    points = [tuple(float(v) for v in p) for p in rig["chains"][chain]]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (
        max(0.0, min(xs) - radius_pct),
        max(0.0, min(ys) - radius_pct),
        min(100.0, max(xs) + radius_pct),
        min(100.0, max(ys) + radius_pct),
    )


def _order_index(name: str) -> int:
    try:
        return _Z_ORDER.index(name)
    except ValueError:
        return _Z_BASE


def plan_layout(rig: dict, variant: str = "staff") -> FerrumLayout:
    """Plan cards, pivots and bones for one approved Ferrum warp rig JSON.

    ``variant`` must be ``staff`` or ``nostaff``; nostaff rig JSON has no
    ``staff_butt`` point or staff chains, so no staff card/bone is created.
    """
    if variant not in ("staff", "nostaff"):
        raise ValueError(f"unknown Ferrum variant {variant!r}")
    if not isinstance(rig, dict) or "points" not in rig:
        raise ValueError("Ferrum layout needs a warp rig JSON object")

    grille_box = rig["boxes"]["grille"]
    pivots: dict[str, tuple[float, float]] = {
        "body": (50.0, float(rig["levels"]["hem"])),
        "head": _point(rig, "neck"),
        "monocle_iris": _point(rig, "monocle"),
        "servo_upper": _point(rig, "servo_mount"),
        "servo_lower": _point(rig, "servo_elbow"),
        "candle": _point(rig, "flame"),
        "flame": _point(rig, "flame"),
        # Grille fill grows from the bottom slat upward; pivot at box bottom.
        "grille": ((grille_box[0] + grille_box[2]) / 2.0, grille_box[3]),
        # The lid closes downward from the top of the monocle crop.
        "monocle_lid": (
            _point(rig, "monocle")[0],
            _point(rig, "monocle")[1]
            - float(rig.get("sizes", {}).get("monocle_rim", 2.54)) / 2
            - FEATHER_PCT,
        ),
    }
    cards: list[Card] = [
        Card("body", (0.0, 0.0, 100.0, 100.0), "body", _order_index("body")),
        Card("head", _ellipse_crop(rig, "head"), "head", _order_index("head"), "head_tilt"),
        Card(
            "servo_upper",
            _chain_bounds(rig, "servo", 3.5),
            "servo_upper",
            _order_index("servo_upper"),
            "servo_a",
        ),
        Card(
            "servo_lower",
            _chain_bounds(rig, "servo_tip", 3.5),
            "servo_lower",
            _order_index("servo_lower"),
            "servo_b",
        ),
        Card("candle", _ellipse_crop(rig, "candle"), "candle", _order_index("candle")),
        Card("flame", _ellipse_crop(rig, "flame"), "flame", _order_index("flame")),
        Card(
            "monocle_iris",
            _monocle_crop(rig),
            "monocle_iris",
            _order_index("monocle_iris"),
            "monocle_iris",
        ),
        Card(
            "monocle_lid",
            _monocle_crop(rig),
            "monocle_lid",
            _order_index("monocle_lid"),
            "monocle_lid",
        ),
        Card("grille", _box_crop(rig, "grille"), "grille", _order_index("grille"), "grille"),
    ]

    # Only the genuinely attached segments are parented. Head, servo mount,
    # candle and staff are independent pivots: breath/hem moves the body card
    # without dragging the neck (see channel_plan's body_hem comment).
    _PARENTS = {
        "grille": "head",
        "monocle_iris": "head",
        "monocle_lid": "head",
        "servo_lower": "servo_upper",
        "flame": "candle",
    }
    bones: list[Bone] = [
        Bone(name, pivot, _PARENTS.get(name)) for name, pivot in pivots.items()
    ]
    if variant == "staff":
        # The staff tilts about the gripping hand (first staff_arm point), so
        # the pole stays joined to the body at every staff_tip excursion;
        # pivoting at the ferrule detached the whole pole from the hand.
        grip = rig["chains"]["staff_arm"][0]
        pivots["staff"] = (float(grip[0]), float(grip[1]))
        # The staff chain in the warp JSON only marks the hand joint; the
        # authored shaft is a slanted pole from the candle head (top of the
        # frame) down to staff_butt. The card is the pole's bounding column,
        # NOT the sleeve/robe next to it: including them dragged a long strip
        # of body through every staff_tip excursion. The gripping hand sits on
        # the pole, inside this column.
        butt_x, _butt_y = _point(rig, "staff_butt")
        arm_x = min(float(p[0]) for p in rig["chains"]["staff_arm"])
        staff_crop = (
            max(0.0, min(arm_x, butt_x) - STAFF_POLE_LEFT_PCT),
            STAFF_POLE_TOP_PCT,
            min(100.0, butt_x + STAFF_POLE_RIGHT_PCT),
            100.0,
        )
        cards.append(
            Card(
                "staff",
                staff_crop,
                "staff",
                _order_index("staff"),
                "staff_tip",
            )
        )
        bones.append(Bone("staff", pivots["staff"]))

    levels = rig["levels"]
    return FerrumLayout(
        variant=variant,
        cards=tuple(cards),
        bones=tuple(bones),
        pivots=pivots,
        hem_level=float(levels["hem"]),
        shoulder_level=float(levels["shoulders"]),
        waist_level=float(levels["waist"]),
        rig=rig,
    )


def channel_plan(
    layout: FerrumLayout, values: dict[str, float]
) -> dict[str, float]:
    """Map SS-PERF channel values to clamped bone/overlay parameters.

    Unknown/absent channels take their documented rest value, so a plan made
    from a partial performance artifact still starts from the pixel-faithful
    rest pose. Values are clamped with the same table the producer uses.
    """
    specs = CHANNEL_SPECS["ferrum"]
    value = {
        name: clamp(name, float(values.get(name, spec["rest"])), "ferrum")
        for name, spec in specs.items()
    }
    # Breath/lean/head lift shorten the visible hem rather than moving the
    # neck pivot; the Blender layer keys this onto the body bone.
    body_hem = -0.35 * value["head_lift"]
    return {
        "head_tilt": value["head_tilt"],
        "head_lift": value["head_lift"],
        "staff_tip": value["staff_tip"] if layout.variant == "staff" else 0.0,
        "staff_lift": value["staff_lift"] if layout.variant == "staff" else 0.0,
        "servo_a": value["servo_a"],
        "servo_b": value["servo_b"],
        "monocle_iris": value["monocle_iris"],
        "monocle_lid": value["monocle_lid"],
        "grille": value["grille"],
        "body_hem": body_hem,
    }
