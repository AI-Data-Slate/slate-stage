"""Look parameters of the set post."""

from __future__ import annotations

import math

from slate_stage.sets import look_math


def test_grain_strength_is_13_over_255():
    assert look_math.grain_strength() == 13 / 255


def test_grain_linear_amplitude_is_a_fraction_of_grain_strength():
    assert 0 < look_math.grain_linear_amplitude() < look_math.grain_strength()


def test_grain_linear_gain_is_subtle_on_dark_sets():
    """EP16 review: 0.25 gave severe black speckle; the aired-look amplitude stays well under."""
    assert 0.03 <= look_math.GRAIN_LINEAR_GAIN <= 0.05
    assert look_math.grain_linear_amplitude() < 0.003


def test_vignette_angle_is_pi_over_five():
    assert look_math.vignette_angle() == math.pi / 5


def test_bloom_threshold_is_point_eight():
    assert look_math.bloom_threshold() == 0.8


def test_only_the_mechanicus_set_raises_the_bloom_threshold():
    assert look_math.bloom_threshold("reliquary_mechanicus_v1") == 1.6
    for ref in ("reliquary_v1", "reliquary_portrait_v1", "primus_math_v1", "mechanicus_screen_v1"):
        assert look_math.bloom_threshold(ref) == 0.8


def test_vignette_gain_is_one_at_centre_and_falls_to_cos_pi5_fourth_at_corner():
    assert look_math.vignette_gain(0.0) == 1.0
    assert math.isclose(look_math.vignette_gain(1.0), math.cos(math.pi / 5) ** 4)
    assert 0.42 < look_math.vignette_gain(1.0) < 0.44


def test_vignette_gain_clamps_beyond_the_corner_and_is_monotonic():
    assert look_math.vignette_gain(2.5) == look_math.vignette_gain(1.0)
    values = [look_math.vignette_gain(i / 10) for i in range(11)]
    assert values == sorted(values, reverse=True)
