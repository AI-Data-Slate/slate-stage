"""Pure look parameters for the set post (grain, vignette, bloom). No bpy.

``blender/sets/post.py`` reads every number from here, so the compositor graph and
the tests agree. Grain and vignette follow the aired ``clips.py`` look
(``noise=alls=13``, ``vignette=PI/5``).
"""

from __future__ import annotations

import math

GRAIN_LEVELS = 13  # ffmpeg ``noise=alls=13`` on a 0..255 scale
BLOOM_THRESHOLD = 0.8
# per set override: at 0.8 the brass, candles and hosts of the mechanicus studio bloomed into a
# golden veil (EP18: dark fraction 0.19 -> 0.40 on cog_close with the bloom off).
SET_BLOOM_THRESHOLD = {"reliquary_mechanicus_v1": 1.6}
# 0.25 speckled dark procedural/linear regions badly (EP16 stage-run-r03 review); 0.04 keeps a
# subtle film grain that does not smudge CRT typography.
GRAIN_LINEAR_GAIN = 0.04


def grain_strength() -> float:
    """Peak grain amplitude as a fraction of full scale (13/255)."""
    return GRAIN_LEVELS / 255.0


def grain_linear_amplitude() -> float:
    """Amplitude actually added in the (scene-linear) compositor.

    ffmpeg adds 13/255 to display values. The compositor adds to linear values, which the
    Standard view transform amplifies ~5x on this dark set, so the amplitude is scaled down.
    """
    return grain_strength() * GRAIN_LINEAR_GAIN


def vignette_angle() -> float:
    """ffmpeg ``vignette`` angle in radians."""
    return math.pi / 5


def vignette_gain(r: float) -> float:
    """Multiplier ``cos(a * min(r, 1)) ** 4`` at ``r`` = distance from centre / half diagonal."""
    return math.cos(vignette_angle() * min(max(r, 0.0), 1.0)) ** 4


def bloom_threshold(set_ref: str | None = None) -> float:
    """Glare threshold of the bloom for ``set_ref``."""
    return SET_BLOOM_THRESHOLD.get(set_ref, BLOOM_THRESHOLD)
