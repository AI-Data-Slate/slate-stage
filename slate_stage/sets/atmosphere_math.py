"""Reliquary atmosphere maths: flame anchors, light clusters, flicker, incense, embers.

Pure Python (stdlib; Pillow only inside ``find_flames``): no numpy and no bpy, so the
Blender hook (``blender/sets/atmosphere.py``), the staging tool and the QA gate all
share one set of numbers. Positions are wide-frame px (1920x1080) unless stated.
"""

from __future__ import annotations

import array
import math
import random
from functools import lru_cache

from slate_stage.sets.reliquary_math import GLASS_Y, STATION_Z, glass_rect_world

# --- flame detection (port of youtube-pilot ``puppet_demo.find_flames``) -----------------
FLAME_R_MIN = 0.93
FLAME_G_MIN = 0.74
FLAME_RB_MIN = 0.18
FLAME_BLOCK = 6
FLAME_BLOCK_MEAN = 0.25
FLAME_MAX_BLOCKS = 40
FRAME_SIZE = (1920, 1080)

# --- flicker ------------------------------------------------------------------------------
FLICKER_HZ_MIN = 0.7
FLICKER_HZ_MAX = 5.2  # STYLE_GUIDE motion rule: candle flicker never above 5.2 Hz
# One component per band; the top band stops at 4.8 Hz so a DFT bin that straddles the
# component (0.25 Hz wide at 96 frames, 24 fps) still reads at or below 5.2 Hz.
FLICKER_BANDS = ((0.7, 1.7), (1.7, 3.2), (3.2, 4.8))
FLICKER_DEPTH_PER_INTENSITY = 0.06
FLICKER_DEPTH_MAX = 0.12

# --- smoke ----------------------------------------------------------------------------------
SMOKE_M_PER_PX = 0.0036  # wide-frame px at the housing depth -> metres
SMOKE_PX_PER_S = 37.5  # middle of style_tokens ``smoke_px_per_s`` [20, 55]

# --- embers ---------------------------------------------------------------------------------
EMBER_COUNT = 44
EMBER_STEP_S = 0.5
EMBER_X = (-3.2, 3.2)
EMBER_Y = (-0.2, 1.4)
EMBER_Z = (-0.5, 2.5)
EMBER_RISE = (0.05, 0.15)
EMBER_SWAY_M = 0.08


def candles_frame_mask(candles_layer):
    """The ``candles`` layer alpha on the wide frame: an ``"L"`` image at ``FRAME_SIZE``.

    The layer is the plate-sized RGBA cut (``plate_crop`` scales it uniformly by
    ``plate_w / 1920`` and pads the rows below it with black), so the alpha is pasted at
    the origin of a ``(w, ceil(1080 * w / 1920))`` canvas and resized with NEAREST (LANCZOS
    would ring at the edges). Padding rows stay 0: no candles there.
    """
    from PIL import Image

    w = candles_layer.width
    canvas = Image.new("L", (w, math.ceil(FRAME_SIZE[1] * (w / FRAME_SIZE[0]) - 1e-6)), 0)
    canvas.paste(candles_layer.getchannel("A"), (0, 0))
    return canvas.resize(FRAME_SIZE, Image.Resampling.NEAREST)


def find_flames(image, mask=None) -> list[tuple[int, int]]:
    """Flame tips on the wide crop: small, very bright warm blobs.

    ``image`` is a PIL image (resized to 1920x1080 when it is not that size). A pixel is
    flame-coloured when R > 0.93, G > 0.74 and R - B > 0.18; 6x6 blocks with more than
    25 % flame pixels are joined 8-connected, and a group of at most 40 blocks is a flame
    (a bigger one is a lit surface). Returns centres in wide-frame px, scan order.

    ``mask`` (optional PIL image, e.g. ``candles_frame_mask``) limits flames to the layer
    they belong to: it is resized to the wide frame with NEAREST, thresholded at 128 and
    eroded by 1 px (so NEAREST vs ``round(fx * k)`` edge rounding can never land outside
    the layer alpha), multiplied onto the flame pixels, and a centroid must itself sit on
    the eroded mask to be kept.
    """
    from PIL import Image, ImageChops, ImageFilter

    rgb = image.convert("RGB")
    if rgb.size != FRAME_SIZE:
        rgb = rgb.resize(FRAME_SIZE, Image.Resampling.LANCZOS)
    r, g, b = rgb.split()
    # Thresholds on 0..1 floats: v / 255 > t  <=>  v > 255 * t.
    mask_img = r.point(lambda v: 255 if v > 255 * FLAME_R_MIN else 0)
    mask_img = ImageChops.multiply(mask_img, g.point(lambda v: 255 if v > 255 * FLAME_G_MIN else 0))
    diff = ImageChops.subtract(r, b)  # clipped at 0, which never exceeds the threshold
    mask_img = ImageChops.multiply(
        mask_img, diff.point(lambda v: 255 if v > 255 * FLAME_RB_MIN else 0)
    )
    mask_bin = None
    if mask is not None:
        allowed = mask.convert("L")
        if allowed.size != FRAME_SIZE:
            allowed = allowed.resize(FRAME_SIZE, Image.Resampling.NEAREST)
        mask_bin = allowed.point(lambda v: 255 if v >= 128 else 0).filter(ImageFilter.MinFilter(3))
        mask_img = ImageChops.multiply(mask_img, mask_bin)
    mask = mask_img
    cols, rows = FRAME_SIZE[0] // FLAME_BLOCK, FRAME_SIZE[1] // FLAME_BLOCK
    # Float BOX resize = exact block means (an 8-bit one rounds 9/36 up over the threshold).
    means = mask.convert("F").resize((cols, rows), Image.Resampling.BOX).tobytes()
    values = array.array("f")
    values.frombytes(means)
    # Block means are k/36 of 255; the threshold sits between k = 9 and k = 10.
    cut = 255 * (FLAME_BLOCK_MEAN + 0.5 / (FLAME_BLOCK**2))
    hot = [v > cut for v in values]
    seen = [False] * len(hot)
    flames: list[tuple[int, int]] = []
    for start in range(len(hot)):
        if not hot[start] or seen[start]:
            continue
        seen[start] = True
        stack, group = [start], []
        while stack:
            cell = stack.pop()
            group.append(cell)
            y, x = divmod(cell, cols)
            for yy in range(max(0, y - 1), min(rows, y + 2)):
                for xx in range(max(0, x - 1), min(cols, x + 2)):
                    other = yy * cols + xx
                    if hot[other] and not seen[other]:
                        seen[other] = True
                        stack.append(other)
        if len(group) <= FLAME_MAX_BLOCKS:
            mx = sum(c % cols for c in group) / len(group)
            my = sum(c // cols for c in group) / len(group)
            fx = int(mx * FLAME_BLOCK + FLAME_BLOCK // 2)
            fy = int(my * FLAME_BLOCK + FLAME_BLOCK // 2)
            if mask_bin is not None and mask_bin.getpixel((fx, fy)) == 0:
                continue
            flames.append((fx, fy))
    return flames


def cluster(points, k: int = 12) -> list[tuple[float, float, int]]:
    """Merge ``points`` into at most ``k`` clusters: ``[(x, y, weight)]``.

    Deterministic: start with one cluster per point sorted by ``(x, y)``; while there are
    more than ``k``, merge the two clusters whose centres are closest (ties: the lowest
    index pair). A centre is the mean of its members, the weight is the member count.
    Sorted by weight descending, then x (then y).
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    groups = [
        [float(x), float(y), 1] for x, y in sorted((float(p[0]), float(p[1])) for p in points)
    ]
    # groups hold [sum_x, sum_y, count]; centres are sum / count.
    while len(groups) > k:
        best: tuple[float, int, int] | None = None
        for i in range(len(groups)):
            ax, ay = groups[i][0] / groups[i][2], groups[i][1] / groups[i][2]
            for j in range(i + 1, len(groups)):
                bx, by = groups[j][0] / groups[j][2], groups[j][1] / groups[j][2]
                d = (ax - bx) ** 2 + (ay - by) ** 2
                if best is None or d < best[0]:
                    best = (d, i, j)
        assert best is not None
        _, i, j = best
        for n in range(3):
            groups[i][n] += groups[j][n]
        del groups[j]
    out = [(g[0] / g[2], g[1] / g[2], int(g[2])) for g in groups]
    out.sort(key=lambda c: (-c[2], c[0], c[1]))
    return out


@lru_cache(maxsize=256)
def _components(light_index: int) -> tuple[tuple[float, float, float], ...]:
    """Three ``(amplitude, hz, phase)`` components with ``sum(|amplitude|) == 1``."""
    rng = random.Random(light_index)
    parts = [
        (rng.uniform(0.5, 1.0), rng.uniform(lo, hi), rng.uniform(0.0, 2 * math.pi))
        for lo, hi in FLICKER_BANDS
    ]
    total = sum(a for a, _, _ in parts)
    return tuple((a / total, f, p) for a, f, p in parts)


def flicker(light_index: int, t: float, depth: float) -> float:
    """Energy multiplier ``1 + depth * sum(a_k sin(2 pi f_k t + phi_k))``, within ``1 +- depth``."""
    wave = sum(a * math.sin(2 * math.pi * f * t + p) for a, f, p in _components(light_index))
    return 1.0 + depth * wave


def flicker_depth(intensity: float) -> float:
    """Flicker depth of a ``candle_flicker`` fx entry: ``min(0.12, 0.06 * intensity)``."""
    return min(FLICKER_DEPTH_MAX, FLICKER_DEPTH_PER_INTENSITY * max(0.0, intensity))


def _active_intensity(fx, kind: str, t: float) -> float:
    """Strongest intensity of the ``kind`` fx entries whose span holds ``t`` (0.0 for none)."""
    hits = [f.intensity for f in fx or () if f.kind == kind and f.t_start <= t < f.t_end]
    return max(hits, default=0.0)


def candle_depth(fx, t: float) -> float:
    """Flicker depth at scene time ``t``: 0.0 (steady) outside every ``candle_flicker`` span."""
    return flicker_depth(_active_intensity(fx, "candle_flicker", t))


def smoke_scale(fx, t: float) -> float:
    """Incense density scale at scene time ``t``: the active ``smoke`` intensity, else 0.0."""
    return _active_intensity(fx, "smoke", t)


def smoke_speed_mps(px_per_s: float) -> float:
    """Incense rise speed: wide-frame px/s at the housing depth to m/s (20-55 px/s: 0.072-0.198)."""
    return px_per_s * SMOKE_M_PER_PX


def glass_pyramid(rect: dict | None = None) -> dict:
    """Slope bounds of the pyramid from the station through the glass rect.

    ``{"x": (lo, hi), "z": (lo, hi)}`` with the slopes ``X / (Y + 8)`` and
    ``(Z - 1.35) / (Y + 8)`` of the glass edges seen from the station (``rect``: a world rect,
    default the wide glass): a world point is in the pyramid when both of its slopes are
    inside the bounds.
    """
    rect = rect or glass_rect_world()
    depth = GLASS_Y + 8.0
    return {
        "x": (rect["x"][0] / depth, rect["x"][1] / depth),
        "z": ((rect["z"][0] - STATION_Z) / depth, (rect["z"][1] - STATION_Z) / depth),
    }


def ember_tracks(
    n: int = EMBER_COUNT, seed: int = 0, duration_s: float = 4.0
) -> list[list[tuple[float, float, float, float]]]:
    """One ``[(t, x, y, z)]`` list per ember, at 0.5 s steps from 0 to ``duration_s``.

    Embers rise at 0.05-0.15 m/s and sway a little, inside ``x -3.2..3.2``,
    ``y -0.2..1.4``, ``z -0.5..2.5``. Each starts low enough to stay in the box for the
    whole duration when the box is tall enough; a longer run wraps to the bottom.
    """
    rng = random.Random(seed)
    steps = max(1, math.ceil(duration_s / EMBER_STEP_S - 1e-9))
    z_lo, z_hi = EMBER_Z
    tracks = []
    for _ in range(n):
        rise = rng.uniform(*EMBER_RISE)
        x0 = rng.uniform(EMBER_X[0] + EMBER_SWAY_M, EMBER_X[1] - EMBER_SWAY_M)
        y0 = rng.uniform(*EMBER_Y)
        room = max(0.0, (z_hi - z_lo) - rise * steps * EMBER_STEP_S)
        z0 = z_lo + rng.uniform(0.0, room if room > 0 else z_hi - z_lo)
        sway_hz = rng.uniform(0.2, 0.6)
        phase = rng.uniform(0.0, 2 * math.pi)
        track = []
        for i in range(steps + 1):
            t = i * EMBER_STEP_S
            z = z_lo + (z0 - z_lo + rise * t) % (z_hi - z_lo)
            x = x0 + EMBER_SWAY_M * math.sin(2 * math.pi * sway_hz * t + phase)
            track.append((t, x, y0, z))
        tracks.append(track)
    return tracks
