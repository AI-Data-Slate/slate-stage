"""Chapel light + atmosphere numbers: card lift, candle banks, incense burner, plume, embers.

Pure Python (stdlib, no bpy): ``blender/sets/chapel.py`` and ``reliquary.py`` only place what
this module computes, so every host builds the same chapel. Positions are wide-frame px
(1920x1080) unless stated; world points go through ``reliquary_math.frame_to_world``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from slate_stage.sets.reliquary_math import BOXES as CAMERA_BOXES
from slate_stage.sets.reliquary_math import (
    FRAME_H,
    FRAME_W,
    GLASS_BOX,
    STATION_Z,
    _px_to_m,
    frame_to_world,
    optics_for_box,
)

# --- base / fill lift ---------------------------------------------------------------------
# Painted layer cards are Emission (1.0) + Diffuse; the lift scales the card emission so the walls,
# housing and floor read on a phone. The back wall gets the most, the foreground silhouette the
# least, so the frame keeps depth instead of going flat.
# ``reliquary_mechanicus_v1`` is the shipped EP16 ``cog_feed`` / ``cog_wide`` set (a 3D brass screen
# over the same painted ``reliquary_v1`` plate), so it gets the whole chapel pass; the portrait and
# primus plates stay as painted.
LIFTED_SETS = ("reliquary_v1", "reliquary_mechanicus_v1")
LAYER_LIFT: dict[str, float] = {"wall": 1.5, "housing": 1.3, "candles": 1.12, "foreground": 1.18}


# --- reliquary_mechanicus_v1 grade (EP16 v7 parity) -------------------------------------------
# The host set is graded on its own so ``reliquary_v1`` keeps its numbers. The brass chapel pass
# read golden and clipped on the EP18 host shots (mean 0.27, dark 13-19%); these values were tuned
# on real renders against the aired EP16 v7 (mean 0.16-0.19, dark 43-57%).
MECHANICUS_SET = "reliquary_mechanicus_v1"
MECHANICUS_LAYER_LIFT: dict[str, float] = {
    "wall": 1.15,
    "housing": 1.1,
    "candles": 1.02,
    "foreground": 1.05,
}
MECHANICUS_CANDLE_LIGHT_W = 36.0  # plate candle point lights (default: atmosphere.LIGHT_ENERGY_W)
MECHANICUS_FLAME_STRENGTH = 2.2  # plate and bank flame cards (default 4.0 / 5.0)
MECHANICUS_VOLUME_DENSITY = 0.01  # incense haze (default: atmosphere.CHAPEL_VOLUME_DENSITY)
MECHANICUS_TUBE_FILAMENT_STRENGTH = 3.0  # vacuum tubes of the 3D screen (material default 13.5)


def layer_lift(set_ref: str | None, layer: str) -> float:
    """Emission multiplier of a layer card; 1.0 for sets that keep the plate as painted."""
    if set_ref not in LIFTED_SETS:
        return 1.0
    table = MECHANICUS_LAYER_LIFT if set_ref == MECHANICUS_SET else LAYER_LIFT
    return table.get(layer, 1.0)


# --- cogitator glass emission floor -------------------------------------------------------
# Linear RGB the glass texture is lightened against (before the glass emission strength of 2.35), so
# a dark texel or the sliver at the edge of ``cog_gap`` still glows a dim phosphor green without a
# flat green plane over the screen detail: about 0.04 at the green peak.
GLASS_FLOOR_RGB = (0.0015, 0.013, 0.004)

# --- host key/rim lift (applied by the chapel hook to the default host lights only) ---------
# actor id -> (key gain, rim gain, light volume-scatter factor); ferrum reads dark in the chapel
# (measured Y=0.07 -> 0.20 at 24/6 and 0.03), nine gets a more restrained warm lift.
HOST_LIGHT_BOOST: dict[str, tuple[float, float, float]] = {
    "ferrum": (24.0, 6.0, 0.03),
    "nine": (6.0, 3.0, 0.08),
}
MECHANICUS_HOST_LIGHT_BOOST: dict[str, tuple[float, float, float]] = {
    "ferrum": (11.0, 4.0, 0.03),
    "nine": (12.0, 9.0, 0.08),  # IX must stand out from the dark louvred wings at 390 px
}


def host_light_boost(set_ref: str | None) -> dict[str, tuple[float, float, float]]:
    """``actor id -> (key gain, rim gain, volume factor)`` of the chapel set ``set_ref``."""
    return MECHANICUS_HOST_LIGHT_BOOST if set_ref == MECHANICUS_SET else HOST_LIGHT_BOOST


# --- IX separation on the small cameras -------------------------------------------------------
# On ``cog_wide`` and ``cog_feed`` IX is 20-30 px wide on a phone and, lit warm, was the same
# colour and brightness as the wax, brass and candles around it. There (and only there: IX reads on
# ``cog_close`` and ``cog_gap``) he is separated by tone, not hue: the same warm ivory bone as on
# those two cameras but brighter, with dark sockets and a red optic, on a soft dark patch that dims
# the fixtures behind him.
@dataclass(frozen=True)
class NineGrade:
    """Look of IX on one camera; lengths of the shade are in units of the cast-mark scale."""

    key_gain: float  # x staging.KEY_ENERGY
    rim_gain: float  # x staging.RIM_ENERGY
    key_color: tuple[float, float, float]
    bone_tint: tuple[float, float, float]  # colour of the greyed skull at full brightness
    bone_range: tuple[float, float]  # painted linear luma drawn black / at full bone brightness
    trim_gain: float  # parchment and claws stay below the bone: a clean skull shape
    crown_gain: float  # candles and lid on top of the skull
    paint_mix: float  # hue of the bone: 0 = flat ``bone_tint``, 1 = the painted card
    optic_gain: float  # the red optic: the one warm accent on the cool skull
    shade_radius: tuple[float, float]
    shade_opacity: float


NINE_RIG = "skull_mk3"
NINE_SHADE_DEPTH_Y = 0.3  # behind both hosts (y ~ 0), in front of the screen and plate candles
NINE_SHADE_CENTER = (0.0, -0.06)  # skull centre from the cast mark, in units of the scale
NINE_GRADES: dict[str, NineGrade] = {
    "cog_wide": NineGrade(
        key_gain=10.0,
        rim_gain=5.0,  # the staging rim is blue: the only cool edge
        key_color=(1.0, 0.87, 0.70),
        bone_tint=(1.0, 0.87, 0.66),
        bone_range=(0.0, 0.36),
        trim_gain=0.15,
        crown_gain=0.42,
        paint_mix=0.7,
        optic_gain=3.0,
        shade_radius=(0.85, 1.05),
        shade_opacity=0.88,
    ),
    "cog_feed": NineGrade(
        key_gain=7.0,  # the marks put the lights closer to him here
        rim_gain=5.0,
        key_color=(1.0, 0.87, 0.70),
        bone_tint=(1.0, 0.87, 0.66),
        bone_range=(0.0, 0.34),
        trim_gain=0.15,
        crown_gain=0.42,
        paint_mix=0.7,
        optic_gain=5.0,
        shade_radius=(0.95, 1.05),
        shade_opacity=0.88,
    ),
}


def camera_for_optics(lens_mm: float, shift: tuple[float, float]) -> str | None:
    """Set camera whose punch-in optics are ``lens_mm`` / ``shift``; None for any other camera."""
    for name, box in CAMERA_BOXES.items():
        want = optics_for_box(box)
        pairs = zip((lens_mm, *shift), (want["lens_mm"], *want["shift"]), strict=True)
        if all(math.isclose(a, b, abs_tol=1e-3) for a, b in pairs):
            return name
    return None


def nine_grade(set_ref: str | None, camera: str | None) -> NineGrade | None:
    """IX grade of a camera of the mechanicus set; None where he keeps the plain host lights."""
    return NINE_GRADES.get(camera or "") if set_ref == MECHANICUS_SET else None


def nine_shade_card(position, scale: float, grade: NineGrade) -> dict:
    """``{"px", "center", "size"}`` of the shade behind IX: wide-frame px rect, world centre, m.

    It lies on the sightline through his skull; its left side stops at the CRT glass, so the text
    is never dimmed.
    """
    m_per_px = _px_to_m(position[1])
    cx = FRAME_W / 2 + (position[0] + NINE_SHADE_CENTER[0] * scale) / m_per_px
    cy = FRAME_H / 2 - (position[2] + NINE_SHADE_CENTER[1] * scale - STATION_Z) / m_per_px
    rx, ry = (r * scale / m_per_px for r in grade.shade_radius)
    x0, x1 = max(cx - rx, GLASS_BOX[2]), cx + rx
    s = _px_to_m(NINE_SHADE_DEPTH_Y)
    return {
        "px": (x0, cy - ry, x1, cy + ry),
        "center": frame_to_world((x0 + x1) / 2, cy, NINE_SHADE_DEPTH_Y),
        "size": ((x1 - x0) * s, 2.0 * ry * s),
    }


# --- candle banks -------------------------------------------------------------------------
BANK_INDEX_BASE = 2000  # flicker index base: apart from the plate lights (0..) and flames (1000..)
BANK_DEPTH_Y = -0.47  # just in front of the ``foreground`` card (-0.4) so no body is hidden
# name, centre x px, base y px (feet on / below the bottom frame edge), count, spread px, tallest px
_BANKS = (
    ("left_ledge", 130.0, 1088.0, 6, 250.0, 118.0),
    ("centre_shelf", 770.0, 1090.0, 5, 230.0, 86.0),
    ("housing_right", 1180.0, 1088.0, 4, 140.0, 80.0),
    ("niche_sill", 1565.0, 1090.0, 6, 280.0, 100.0),
    ("right_ledge", 1795.0, 1088.0, 4, 150.0, 108.0),
)


def candle_banks() -> list[dict]:
    """Painterly banks on the ledges: a tallest candle near the middle, the rest falling away.

    ``[{name, light_px: (x, y), candles: [{index, x_px, base_px, height_px, radius_px}]}]``;
    deterministic (seeded per bank), heights all distinct.
    """
    banks, index = [], BANK_INDEX_BASE
    for b, (name, cx, base, n, spread, tallest) in enumerate(_BANKS):
        rng = random.Random(7000 + b)
        peak = n // 2
        candles = []
        for i in range(n):
            frac = (i + 0.5) / n - 0.5
            x = cx + spread * frac + rng.uniform(-0.05, 0.05) * spread
            h = tallest * (1.0 - 0.2 * abs(i - peak)) * rng.uniform(0.9, 1.0)
            candles.append(
                {
                    "index": index,
                    "x_px": round(x, 1),
                    "base_px": round(base + rng.uniform(-6.0, 6.0), 1),
                    "height_px": round(h, 1),
                    "radius_px": round(rng.uniform(8.0, 12.0), 1),
                }
            )
            index += 1
        tallest_c = candles[peak]
        banks.append(
            {
                "name": name,
                "light_px": (cx, tallest_c["base_px"] - tallest_c["height_px"]),
                "candles": candles,
            }
        )
    return banks


# --- incense burner and plume -------------------------------------------------------------
BURNER_PX = (500.0, 1050.0)  # foot of the burner in the wide frame: left of the screen
BURNER_Y = -0.5  # in front of the foreground card (-0.4) so the robe cannot mask it
# brass lathe profile (radius, height) m: foot, stem, flared bowl, lip, inner bowl, coal bed
_BURNER_PROFILE = (
    (0.055, 0.0), (0.055, 0.010), (0.022, 0.018), (0.013, 0.026), (0.013, 0.075),
    (0.040, 0.090), (0.085, 0.126), (0.088, 0.130), (0.074, 0.130), (0.045, 0.105), (0.0, 0.100),
)  # fmt: skip
PLUME_SEGMENTS = 14
PLUME_HEIGHT_M = 0.55  # short: the top stays below the glass (py > 790) in the wide frame
PLUME_SWAY_M = 0.07
PLUME_RISE_MPS = 0.09
PLUME_WIDTH_M = 0.5  # card width; wisps are narrower (``plume_half_width_m``)
PLUME_Y = BURNER_Y - 0.02


def burner_profile() -> list[tuple[float, float]]:
    return list(_BURNER_PROFILE)


def burner_foot_world() -> tuple[float, float, float]:
    """World point of the burner foot (on the ledge line)."""
    return frame_to_world(BURNER_PX[0], BURNER_PX[1], BURNER_Y)


def burner_world() -> tuple[float, float, float]:
    """World point of the lip of the ember bowl: the plume starts here."""
    x, y, z = burner_foot_world()
    return x, y, z + max(h for _, h in _BURNER_PROFILE)


def plume_half_width_m(s: float) -> float:
    """Half width (m) of the smoke wisp at height fraction ``s``; mirrored in the shader."""
    return 0.03 + 0.09 * s


def plume_card_px() -> tuple[float, float, float, float]:
    """Wide-frame px rect ``(x0, y0, x1, y1)`` of the plume card (width included)."""
    bx, _, bz = burner_world()
    s = _px_to_m(PLUME_Y)
    cx = FRAME_W / 2 + bx / s
    half = PLUME_WIDTH_M / 2 / s
    y1 = FRAME_H / 2 - (bz - STATION_Z) / s
    y0 = FRAME_H / 2 - (bz + PLUME_HEIGHT_M - STATION_Z) / s
    return (cx - half, y0, cx + half, y1)


def plume_centerline(t: float) -> list[tuple[float, float, float]]:
    """Winding centreline ``[(x, y, z)]`` of the smoke column at scene time ``t``.

    Anchored at the bowl (no offset at the bottom); the lateral offset is a travelling wave that
    grows with height and drifts up the column with ``PLUME_RISE_MPS``, so it visibly winds.
    """
    bx, _, bz = burner_world()
    out = []
    for k in range(PLUME_SEGMENTS + 1):
        s = k / PLUME_SEGMENTS
        phase = 2 * math.pi * (1.4 * s - PLUME_RISE_MPS * t / PLUME_HEIGHT_M * 1.4)
        sway = PLUME_SWAY_M * s
        x = bx + sway * math.sin(phase) + 0.35 * sway * math.sin(2.3 * phase + 1.1)
        out.append((x, PLUME_Y, bz + s * PLUME_HEIGHT_M))
    return out


# --- embers -------------------------------------------------------------------------------
EMBER_MOTE_COUNT = 12
EMBER_MOTE_SWAY_M = 0.04
EMBER_MOTE_MAX_SPAN_M = 0.45


def ember_sources() -> list[tuple[float, float, float]]:
    """Burner bowl first, then the tallest candle of every bank."""
    sources = [burner_world()]
    for bank in candle_banks():
        px, py = bank["light_px"]
        sources.append(frame_to_world(px, py, BANK_DEPTH_Y))
    return sources


def ember_mote_params(seed: int = 0) -> list[dict]:
    """Per mote: source point, loop period (s), rise span (m), phase offset (s), sway phase."""
    rng = random.Random(seed + 4242)
    sources = ember_sources()
    out = []
    for i in range(EMBER_MOTE_COUNT):
        # the burner feeds every third mote, the candle banks the rest
        source = sources[0] if i % 3 == 0 else sources[1 + (i % (len(sources) - 1))]
        period = rng.uniform(4.0, 7.0)
        span = min(rng.uniform(0.04, 0.08) * period, EMBER_MOTE_MAX_SPAN_M)
        out.append(
            {
                "source": source,
                "dx": rng.uniform(-0.08, 0.08),
                "period_s": period,
                "span_m": span,
                "offset_s": rng.uniform(0.0, period),
                "sway_phase": rng.uniform(0.0, 2 * math.pi),
            }
        )
    return out


def ember_mote_state(i: int, t: float) -> tuple[float, float, float, float]:
    """``(x, y, z, scale)`` of mote ``i`` at scene time ``t`` (incl. ``start_s``).

    A deterministic periodic orbit: each cycle rises ``span_m`` from the source and is scaled
    ``0 -> 1 -> 0`` so the wrap is invisible; it never drifts away however long the render.
    """
    p = ember_mote_params()[i]
    sx, sy, sz = p["source"]
    phase = ((t + p["offset_s"]) % p["period_s"]) / p["period_s"]
    sway = EMBER_MOTE_SWAY_M * math.sin(2 * math.pi * t / p["period_s"] + p["sway_phase"])
    return (sx + p["dx"] + sway, sy, sz + p["span_m"] * phase, math.sin(math.pi * phase) ** 0.5)


# --- brass rim: specular strips for the 3D Mechanicus screen -----------------------------------
# The set world is zero and the candle lights are light-linked to the painted cards only, so the
# metallic 3D screen (gunmetal armor, brass bezel) had nothing to reflect and read as a dark
# olive-brown slab. Four warm strip lights are placed in the screen's own plane, one beyond each
# edge of the armor, and linked to the screen objects alone. A chamfer that tilts 45 degrees
# towards the camera mirrors the camera ray straight out along that edge's axis (top chamfer ->
# up, left chamfer -> left ...), so each strip is the reflection a viewer sees on the matching
# bevel: a thin, warm, broken highlight on the brass bezel and the gunmetal lip. Diffuse stays
# low so the strips read as reflections and never flatten the armor.
BRASS_RIM_SETS = ("reliquary_mechanicus_v1",)
BRASS_RIM_INDEX_BASE = 3000  # flicker index base, apart from plates (0..), flames, banks (2000..)
BRASS_RIM_COLOR = (1.0, 0.74, 0.40)
STEEL_RIM_COLOR = (0.80, 0.87, 1.0)  # the gunmetal armor catches a cool neutral edge, not gold
STEEL_RIM_GAIN = 0.7
BRASS_RIM_REACH_M = 0.55  # strip centre beyond the armor edge (metres)
BRASS_RIM_FORWARD_M = 0.18  # strip plane in front of the screen origin (towards the camera)
BRASS_RIM_THICKNESS_M = 0.22  # strip width across its short side
# The strips mirror straight into the camera, so their energy sets the bevel highlight level: at
# 112/60/75 W they were clipped pale-gold bars. "left" also mirrors off the outer chamfer of the
# left louvred wing (cog_wide column 146: p95 209 at 11 W). "right" mirrors off a flat face of the
# screen that the punch-in cameras show at 4x, so it stays the lowest.
BRASS_RIM_ENERGY_W = {"top": 14.0, "bottom": 9.0, "left": 7.0, "right": 3.0}
BRASS_RIM_SPECULAR = 2.0  # light specular_factor: dominates the reflection
BRASS_RIM_DIFFUSE = 0.04  # light diffuse_factor: barely lifts the armor face


def brass_rim_lights() -> list[dict]:
    """``[{name, index, pos, rotation_deg, size, energy_w}]`` of the four brass rim strips.

    ``pos`` is the world point of the strip centre, ``rotation_deg`` the Euler XYZ that aims the
    area light (local -Z) at the screen, ``size`` the (long, short) edge in metres. The numbers
    follow the shipped 3D screen: ``host_screen_placement`` and the armor half extents of
    ``mechanicus_screen_math`` for the ``reliquary`` variant.
    """
    from slate_stage.sets.mechanicus_screen_math import screen_dimensions
    from slate_stage.sets.reliquary_math import host_screen_placement

    place = host_screen_placement()
    dims = screen_dimensions("reliquary", place["screen_w"], place["screen_h"])
    cx, cy, cz = place["center"]
    y = cy - BRASS_RIM_FORWARD_M
    long_w = 2.0 * dims.hw_out * 0.95
    long_h = 2.0 * dims.hh_out * 0.95
    thick = BRASS_RIM_THICKNESS_M
    reach_x = dims.hw_out + BRASS_RIM_REACH_M
    reach_z = dims.hh_out + BRASS_RIM_REACH_M
    specs = (
        ("top", (cx, y, cz + reach_z), (0.0, 0.0, 0.0), (long_w, thick)),
        ("bottom", (cx, y, cz - reach_z), (180.0, 0.0, 0.0), (long_w, thick)),
        ("left", (cx - reach_x, y, cz), (0.0, -90.0, 0.0), (long_h, thick)),
        ("right", (cx + reach_x, y, cz), (0.0, 90.0, 0.0), (long_h, thick)),
    )
    return [
        {
            "name": name,
            "index": BRASS_RIM_INDEX_BASE + i,
            "pos": pos,
            "rotation_deg": rot,
            "size": size,
            "energy_w": BRASS_RIM_ENERGY_W[name],
        }
        for i, (name, pos, rot, size) in enumerate(specs)
    ]


# --- brass fill: one broad soft reflection for the screen metal ---------------------------------
# The screen materials are metallic (no diffuse response), so with low rim strips the bezel was a
# black hole. A large warm area light behind the camera is mirrored evenly by the front faces and
# shows the brass texture without a line highlight. Linked to the screen rim groups only.
BRASS_FILL_ENERGY_W = 44.0
BRASS_FILL_POS = (0.0, -3.0, 2.2)
BRASS_FILL_ROTATION_DEG = (75.0, 0.0, 0.0)
BRASS_FILL_SIZE_M = (5.0, 3.0)

# The bronze funnel round the CRT is excluded from the rim and brass fill groups (it lines the
# glass), and its walls face the screen centre, so as a metal it mirrored nothing and read as a
# featureless black ring (29% of the cog_feed non-glass pixels below 5/255). On the host copy it
# is made less metallic and gets its own fill, linked to the funnel alone: no light reaches the
# glass.
FUNNEL_NAME_PART = "_InnerFunnel"
MECHANICUS_FUNNEL_METALLIC = 0.3  # mechanicus_screen Mat_DarkBronze: 0.90
FUNNEL_FILL_ENERGY_W = 150.0  # placed and sized like the brass fill
