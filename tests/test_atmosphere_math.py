"""Flame finder, clustering, flicker, smoke speed, glass pyramid and ember tracks."""

from __future__ import annotations

import math

import pytest
from PIL import Image, ImageDraw

from slate_stage.sets import atmosphere_math as am
from slate_stage.sets.reliquary_math import STATION_Z, glass_rect_world


def _flame_image(blobs, size=(1920, 1080)) -> Image.Image:
    image = Image.new("RGB", size, (30, 24, 20))
    draw = ImageDraw.Draw(image)
    for x, y, half_w, half_h in blobs:
        draw.rectangle((x - half_w, y - half_h, x + half_w, y + half_h), fill=(255, 235, 120))
    return image


def test_find_flames_finds_synthetic_flames_at_their_centres():
    blobs = [(300, 700, 9, 15), (1500, 820, 9, 15), (960, 400, 12, 12)]
    found = am.find_flames(_flame_image(blobs))
    assert len(found) == 3
    for x, y, *_ in blobs:
        assert any(abs(fx - x) <= 6 and abs(fy - y) <= 6 for fx, fy in found), (x, y, found)


def test_find_flames_ignores_big_lit_surfaces_and_cool_or_dim_pixels():
    big = _flame_image([(900, 500, 150, 150)])  # a lit surface, far above 40 blocks
    assert am.find_flames(big) == []
    dim = Image.new("RGB", (1920, 1080), (200, 160, 80))  # warm but below R > 0.93
    assert am.find_flames(dim) == []
    white = Image.new("RGB", (1920, 1080), (255, 255, 255))  # R - B is 0
    assert am.find_flames(white) == []


def test_find_flames_needs_more_than_a_quarter_of_a_block():
    image = Image.new("RGB", (1920, 1080), (0, 0, 0))
    # Exactly 9 of 36 pixels in the block at (60, 60): not above 0.25.
    for dy in range(3):
        for dx in range(3):
            image.putpixel((60 + dx, 60 + dy), (255, 235, 120))
    assert am.find_flames(image) == []
    image.putpixel((63, 60), (255, 235, 120))  # a tenth pixel
    assert am.find_flames(image) == [(63, 63)]


def test_find_flames_resizes_other_sizes_to_the_wide_frame():
    found = am.find_flames(_flame_image([(480, 350, 5, 8)], size=(960, 540)))
    assert len(found) == 1
    assert abs(found[0][0] - 960) <= 8 and abs(found[0][1] - 700) <= 8


def test_cluster_is_deterministic_and_returns_at_most_k():
    points = [
        (x * 37 % 1900, y * 53 % 1000) for x, y in zip(range(1, 31), range(30, 0, -1), strict=True)
    ]
    first = am.cluster(points, k=12)
    assert first == am.cluster(list(reversed(points)), k=12)
    assert len(first) == 12
    assert sum(w for _, _, w in first) == len(points)
    weights = [(-w, x) for x, _, w in first]
    assert weights == sorted(weights)


def test_cluster_with_few_points_keeps_them_and_k_one_is_the_mean():
    assert am.cluster([(10, 20), (30, 40)], k=12) == [(10.0, 20.0, 1), (30.0, 40.0, 1)]
    assert am.cluster([], k=3) == []
    ((x, y, w),) = am.cluster([(0, 0), (10, 0), (20, 30)], k=1)
    assert (x, y, w) == (10.0, 10.0, 3)
    with pytest.raises(ValueError):
        am.cluster([(0, 0)], k=0)


def test_cluster_merges_the_closest_pair_first_with_lowest_index_on_ties():
    # Sorted: (0,0) (1,0) (10,0) (11,0): the pairs (0,1) and (2,3) tie at distance 1; the
    # lowest index pair merges first, then the next one, leaving two weight-2 clusters.
    out = am.cluster([(11, 0), (0, 0), (10, 0), (1, 0)], k=2)
    assert out == [(0.5, 0.0, 2), (10.5, 0.0, 2)]
    out = am.cluster([(11, 0), (0, 0), (10, 0), (1, 0)], k=3)
    assert out == [(0.5, 0.0, 2), (10.0, 0.0, 1), (11.0, 0.0, 1)]


@pytest.mark.parametrize("light_index", range(16))
def test_flicker_components_are_in_band_and_amplitudes_sum_to_one(light_index):
    parts = am._components(light_index)
    assert len(parts) == 3
    assert sum(abs(a) for a, _, _ in parts) == pytest.approx(1.0)
    for _, hz, _ in parts:
        assert 0.7 <= hz <= 5.2


@pytest.mark.parametrize("depth", [0.0, 0.06, 0.12])
def test_flicker_stays_within_one_plus_minus_depth(depth):
    values = [am.flicker(i, n / 240, depth) for i in range(12) for n in range(2400)]
    assert min(values) >= 1 - depth - 1e-12
    assert max(values) <= 1 + depth + 1e-12
    if depth == 0.0:
        assert set(values) == {1.0}
    else:
        assert max(values) - min(values) > depth  # it does move


def test_flicker_lights_differ_and_repeat():
    series = [[am.flicker(i, n / 24, 0.1) for n in range(48)] for i in (0, 1)]
    assert series[0] != series[1]
    assert series[0] == [am.flicker(0, n / 24, 0.1) for n in range(48)]


def test_flicker_depth_is_linear_then_capped():
    assert am.flicker_depth(0.0) == 0.0
    assert am.flicker_depth(1.0) == pytest.approx(0.06)
    assert am.flicker_depth(2.0) == pytest.approx(0.12)
    assert am.flicker_depth(5.0) == 0.12


def test_fx_spans_set_the_depth_and_the_smoke_scale():
    from slate_stage.schema import FX

    fx = [
        FX(id="a", kind="candle_flicker", t_start=1.0, t_end=3.0, intensity=1.0),
        FX(id="b", kind="candle_flicker", t_start=2.0, t_end=4.0, intensity=3.0),
        FX(id="c", kind="smoke", t_start=0.0, t_end=2.0, intensity=2.0),
        FX(id="d", kind="shake", t_start=0.0, t_end=9.0, intensity=5.0),
    ]
    assert am.candle_depth(fx, 0.5) == 0.0  # steady outside every span
    assert am.candle_depth(fx, 1.5) == pytest.approx(0.06)
    assert am.candle_depth(fx, 2.5) == 0.12  # the stronger entry wins, capped
    assert am.candle_depth(fx, 4.0) == 0.0  # t_end is exclusive
    assert am.smoke_scale(fx, 1.0) == 2.0
    assert am.smoke_scale(fx, 2.0) == 0.0
    assert am.candle_depth([], 1.0) == 0.0 and am.smoke_scale(None, 1.0) == 0.0


def test_smoke_speed_converts_px_per_second_at_housing_depth():
    assert am.smoke_speed_mps(20) == pytest.approx(0.072)
    assert am.smoke_speed_mps(55) == pytest.approx(0.198)


def test_glass_pyramid_is_the_station_view_of_the_glass_rect():
    pyramid = am.glass_pyramid()
    rect = glass_rect_world()
    depth = rect["y"] + 8.0
    assert pyramid["x"] == pytest.approx((rect["x"][0] / depth, rect["x"][1] / depth))
    assert pyramid["z"] == pytest.approx(
        ((rect["z"][0] - STATION_Z) / depth, (rect["z"][1] - STATION_Z) / depth)
    )
    # The glass rect [314,206,1084,790] under the 50 mm station is a pyramid, so every
    # point of the glass edge at any depth has the same slopes.
    x_lo, x_hi = pyramid["x"]
    assert x_lo == pytest.approx((314 - 960) * 0.72 / 1920)
    assert x_hi == pytest.approx((1084 - 960) * 0.72 / 1920)
    assert pyramid["z"][1] == pytest.approx((540 - 206) * 0.72 / 1920)
    assert pyramid["z"][0] == pytest.approx((540 - 790) * 0.72 / 1920)


def test_ember_tracks_shape_bounds_and_determinism():
    tracks = am.ember_tracks(duration_s=4.0)
    assert len(tracks) == 44
    assert tracks == am.ember_tracks(duration_s=4.0)
    assert tracks != am.ember_tracks(seed=1, duration_s=4.0)
    for track in tracks:
        assert [t for t, *_ in track] == [i * 0.5 for i in range(9)]
        for _, x, y, z in track:
            assert -3.2 <= x <= 3.2
            assert -0.2 <= y <= 1.4
            assert -0.5 <= z <= 2.5
        rises = [b[3] - a[3] for a, b in zip(track, track[1:], strict=False)]
        assert all(0.05 * 0.5 - 1e-9 <= r <= 0.15 * 0.5 + 1e-9 for r in rises)


def test_ember_tracks_cover_a_non_multiple_duration_and_wrap_on_long_runs():
    short = am.ember_tracks(n=3, duration_s=1.2)
    assert [t for t, *_ in short[0]] == [0.0, 0.5, 1.0, 1.5]
    long = am.ember_tracks(n=5, duration_s=120.0)
    assert all(-0.5 <= z <= 2.5 for track in long for *_, z in track)
    assert math.isclose(long[0][-1][0], 120.0)


# --- candles-alpha masking (SS-SLICE.1a) -------------------------------------------------


def _alpha_layer(rects, size=(1920, 1080)) -> Image.Image:
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    for rect in rects:
        layer.paste((10, 10, 10, 255), rect)
    return layer


def test_candles_frame_mask_is_frame_sized_alpha_pasted_at_origin():
    layer = _alpha_layer([(0, 0, 100, 50)], size=(688, 384))
    mask = am.candles_frame_mask(layer)
    assert mask.mode == "L"
    assert mask.size == am.FRAME_SIZE
    k = 1920 / 688
    assert mask.getpixel((int(50 * k), int(25 * k))) == 255
    assert mask.getpixel((int(150 * k), int(25 * k))) == 0
    # The plate is shorter than the frame: rows below it are padding, not candles.
    assert mask.getpixel((100, 1079)) == 0


def test_find_flames_with_a_mask_blocks_off_mask_highlights_and_keeps_on_mask_candles():
    image = _flame_image([(300, 700, 9, 15), (1500, 820, 9, 15)])
    mask = Image.new("L", am.FRAME_SIZE, 0)
    mask.paste(255, (200, 600, 400, 800))  # only the first blob is on the candles layer
    found = am.find_flames(image, mask=mask)
    assert len(found) == 1
    assert abs(found[0][0] - 300) <= 6 and abs(found[0][1] - 700) <= 6
    assert len(am.find_flames(image)) == 2  # unmasked behaviour is unchanged


def test_find_flames_mask_resizes_other_sizes_with_nearest():
    image = _flame_image([(300, 700, 9, 15)])
    mask = Image.new("L", (960, 540), 0)
    mask.paste(255, (100, 300, 200, 400))  # frame px (200..400, 600..800)
    assert len(am.find_flames(image, mask=mask)) == 1


def test_find_flames_mask_is_binarised_at_128():
    image = _flame_image([(300, 700, 9, 15)])
    faint = Image.new("L", am.FRAME_SIZE, 100)  # alpha < 128 is off the layer
    assert am.find_flames(image, mask=faint) == []
    solid = Image.new("L", am.FRAME_SIZE, 128)
    assert len(am.find_flames(image, mask=solid)) == 1


def test_find_flames_drops_centroids_outside_the_eroded_mask():
    # One 6x12 block pair with its centroid at (297, 702). The mask edge (raw x <= 297) erodes
    # to x <= 296: half the flame survives the multiply, but the centroid pixel is outside.
    image = _flame_image([(297, 702, 3, 6)])
    assert am.find_flames(image) == [(297, 702)]
    mask = Image.new("L", am.FRAME_SIZE, 0)
    mask.paste(255, (200, 600, 298, 800))
    assert am.find_flames(image, mask=mask) == []
    mask.paste(255, (200, 600, 300, 800))  # edge at 298 after erosion: centroid inside
    assert am.find_flames(image, mask=mask) == [(297, 702)]


def test_find_flames_erodes_the_mask_by_one_pixel():
    image = _flame_image([(300, 700, 9, 15)])
    # A 1 px wide column through the flame vanishes under MinFilter(3).
    mask = Image.new("L", am.FRAME_SIZE, 0)
    mask.paste(255, (300, 600, 301, 800))
    assert am.find_flames(image, mask=mask) == []
    mask.paste(255, (297, 600, 304, 800))  # 7 px wide survives (5 px after erosion)
    assert len(am.find_flames(image, mask=mask)) == 1
