"""The 9 x 33 scroll-v7 cloth: deterministic, skull-driven, settles, never stretches."""

from __future__ import annotations

import math

import pytest

from slate_stage.rigs import nine_scroll as ns
from slate_stage.rigs import nine_watch_layout as wl


def _level(frames: int):
    return ns.carrier([0.0] * frames, [0.0] * frames)


def test_hangs_from_the_pinned_bridge_and_settles_plumb():
    drive = _level(40)
    out = ns.solve(drive)
    assert len(out) == 40 and all(len(f) == ns.ROWS * ns.COLS for f in out)
    last = out[-1]
    for c in range(ns.COLS):  # the upper bridge row is pinned to the crossbar
        x, y, z = last[c]
        assert z == pytest.approx(drive[-1][2])
    # the tip hangs below the pin under gravity
    assert last[(ns.ROWS - 1) * ns.COLS + 4][1] - last[4][1] > 0.9 * ns.LENGTH
    assert all(math.isfinite(v) for p in last for v in p)


def test_cloth_does_not_stretch():
    out = ns.solve(_level(30))[-1]
    rest = ns.LENGTH / (ns.ROWS - 1)
    for r in range(ns.ROWS - 1):
        a, b = out[r * ns.COLS + 4], out[(r + 1) * ns.COLS + 4]
        length = math.dist(a, b)
        assert abs(length / rest - 1.0) < 0.04


def test_deterministic():
    drive = ns.carrier([math.sin(i / 7.0) * 3 for i in range(20)], [0.0] * 20)
    assert ns.solve(drive) == ns.solve(drive)


def test_lags_a_step_of_the_skull_and_settles():
    # scroll-v7 test_lag_and_settle: a sideways shove drags the free tip behind the bridge
    frames = 160
    drive = [(0.0, 0.0, wl.PAPER_SOCKET_HEAD[2], 0.0) for _ in range(frames)]
    for t in range(21, 30):
        drive[t] = (0.08 * (t - 21) / 8.0, 0.0, drive[0][2], 0.0)
    for t in range(30, frames):
        drive[t] = (0.08, 0.0, drive[0][2], 0.0)
    out = ns.solve(drive, draft=0.0)
    tip = [f[(ns.ROWS - 1) * ns.COLS + 4][0] for f in out]
    assert tip[25] < 0.028  # still trailing the bridge
    assert max(tip[31:90]) > 0.082  # swings past, then
    assert abs(tip[-1] - 0.08) < 0.004  # settles plumb under the new pin


def test_carrier_reads_only_the_skull_channels():
    # speech cannot reach the sheet: the carrier is a pure function of (tilt, hover)
    a = ns.carrier([0.0, 2.0, -1.0], [0.0, 3.0, 1.0])
    assert a == ns.carrier([0.0, 2.0, -1.0], [0.0, 3.0, 1.0])
    assert a[0][:2] == (0.0, 0.0)  # relative to frame 0
    assert all(c[2] == wl.PAPER_SOCKET_HEAD[2] for c in a)  # fixed depth in the cranium
    with pytest.raises(ValueError):
        ns.carrier([0.0], [float("nan")])
    with pytest.raises(ValueError):
        ns.carrier([], [])


def test_socket_projects_forty_px_aft_and_185_down_on_the_midline():
    x, y = ns.socket_px(0.0, 0.0)
    roll = math.radians(wl.VIEW_DEGREES)
    # view roll about the anchor; before it the midline socket is (40, 185) (test_mount7)
    assert x == pytest.approx(math.cos(roll) * 40.0 - math.sin(roll) * 185.0)
    assert y == pytest.approx(math.sin(roll) * 40.0 + math.cos(roll) * 185.0)
    assert ns.socket_px(0.0, 10.0)[1] == pytest.approx(y - 10.0)


def test_local_surface_returns_the_pin_to_a_fixed_head_point():
    # the sheet is parented to the rolling root: the pin must be the same root-local point
    tilt, hover = [0.0, 3.0, -2.0, 4.0], [0.0, 5.0, -4.0, 2.0]
    drive = ns.carrier(tilt, hover)
    surface = ns.solve(drive)
    pin0 = ns.socket_px(tilt[0], hover[0])
    rest = ns.socket_px(0.0, 0.0)
    for i in range(len(tilt)):
        local = ns.local_surface(surface[i], drive[i][:3], tilt[i], hover[i], pin0)
        # the centre top vertex is the pin (row 0, column 4)
        assert local[4] == pytest.approx(rest, abs=1e-6)


def test_uv_rows_replicate_the_leader_then_run_the_whole_paper():
    v = ns.texture_rows()
    assert v[0] == 0.0 and v[-1] == pytest.approx(1.0)
    assert all(b >= a for a, b in zip(v, v[1:], strict=False))
    assert v[3] == 0.0  # still inside the 140-px leader
