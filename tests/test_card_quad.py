"""TDD RED: pure quad geometry for alpha cards (no bpy required).

Rig-percent y is measured downward from the top of the cut-out; Blender's z
is upward. The pivot is the origin of the returned quad, so a top-edge pivot
(y=0) hangs the card below the origin, and a feet pivot (y=100) stands it above.
"""

from __future__ import annotations

import sys
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))


def _quad(height_m, origin_pct, uv_crop=None, width_px=100, height_px=100):
    from rigs.cards import card_quad

    return card_quad(
        height_m=height_m,
        origin_pct=origin_pct,
        uv_crop=uv_crop,
        width_px=width_px,
        height_px=height_px,
    )


def test_pivot_at_top_edge_hangs_card_below_origin():
    left, right, bottom, top, uvs = _quad(2.0, (50.0, 0.0))
    assert (bottom, top) == (-2.0, 0.0)
    assert (left, right) == (-1.0, 1.0)


def test_pivot_at_centre_straddles_origin():
    left, right, bottom, top, uvs = _quad(2.0, (50.0, 50.0))
    assert (bottom, top) == (-1.0, 1.0)
    assert (left, right) == (-1.0, 1.0)


def test_pivot_at_feet_stands_card_above_origin():
    left, right, bottom, top, uvs = _quad(2.0, (50.0, 100.0))
    assert (bottom, top) == (0.0, 2.0)
    assert (left, right) == (-1.0, 1.0)


def test_uv_crop_keeps_pivot_frame_and_flips_v_axis():
    # A 2 m-tall, 2 m-wide card cropped to its lower-right quarter with the
    # pivot still at the full cut-out's centre (50%, 50%).
    left, right, bottom, top, uvs = _quad(
        2.0,
        (50.0, 50.0),
        uv_crop=(50.0, 50.0, 100.0, 100.0),
        width_px=200,
        height_px=100,
    )
    assert (left, right) == (0.0, 2.0)
    assert (bottom, top) == (-1.0, 0.0)
    # Blender v runs upward; rig y downward. Crop's top (y=50%) maps to v=0.5,
    # bottom (y=100%) to v=0; corners are (u, v) in mesh vertex order
    # bottom-left, bottom-right, top-right, top-left.
    assert uvs == ((0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (0.5, 0.5))


def test_aspect_comes_from_pixel_size():
    left, right, _bottom, _top, _uvs = _quad(2.0, (50.0, 50.0), width_px=400, height_px=100)
    assert right - left == 8.0
