"""``scroll_motion``: the real scene carrier is read as baked and a stale bake fails closed."""

from __future__ import annotations

import io
import json
import math
import struct
import zipfile
from array import array

import pytest

from slate_stage.rigs import nine_scroll as ns
from slate_stage.rigs import nine_watch_clearance as clr
from slate_stage.rigs import nine_watch_layout as wl
from slate_stage.rigs import scroll_motion as sm

META = {
    "parchment": {
        "socket": list(wl.PAPER_SOCKET_HEAD),
        "driver": "nine_skull",
        "mount": wl.PAPER_MOUNT,
    }
}
SIG = "ab" * 32


def _npy(descr: str, shape: tuple, payload: bytes) -> bytes:
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}"
    header = header.ljust(((len(header) + 11) // 64 + 1) * 64 - 11 - 1) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode() + payload


def _floats(values, code):
    return array(code, values).tobytes()


def _bake(path, frames=6, *, socket=None, fps=30, params=None, sig=SIG, move_pin=0.0):
    drive = [(0.01 * math.sin(f), 0.185 + 0.002 * f, -0.08, 0.02 * f) for f in range(frames)]
    surface = ns.solve(drive)
    flat = [v for pts in surface for p in pts for v in p]
    if move_pin:
        flat[4 * 3] += move_pin  # frame 0, bridge-row centre cell
    members = {
        "root": _npy("<f8", (frames, 4), _floats([v for d in drive for v in d], "d")),
        "points": _npy("<f4", (frames, ns.ROWS, ns.COLS, 3), _floats(flat, "f")),
        "socket": _npy("<f8", (3,), _floats(socket or wl.PAPER_SOCKET_HEAD, "d")),
        "fps": _npy("<i8", (), _floats([fps], "q")),
        "parameters": _npy(
            "<U60", (), json.dumps(params or ns.PARAMS).ljust(60).encode("utf-32-le")
        ),
        "rig": _npy("<U64", (), sig.ljust(64, "\0").encode("utf-32-le")),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(f"{name}.npy", data)
    path.write_bytes(buf.getvalue())
    return drive


def test_load_returns_the_baked_carrier_unreconstructed(tmp_path):
    bake = tmp_path / "scroll_motion.npz"
    drive = _bake(bake)
    motion = sm.load(bake, META)
    assert motion.frames == 6 and motion.signature == SIG and motion.fps == 30
    assert motion.drive == [pytest.approx(d) for d in drive]


TILT = [0.0, 4.0, 8.0, 9.0, -7.0]  # beyond the old +-5 degree clamp
HOVER = [0.0, 6.0, -3.0, 12.0, 2.0]
SIDE = [0.0, 30.0, 60.0, -20.0, 5.0]


def _carrier_with_side(tilt, hover, side):
    """``ns.carrier`` with a baked lateral shift added to x (1,000 px per unit)."""
    return [
        (d[0] + s / 1000.0, d[1], d[2], d[3])
        for d, s in zip(ns.carrier(tilt, hover), side, strict=True)
    ]


SCENE_SOCKET = (0.0, 0.185, -0.080)  # kit7/scroll_sim.py SOCKET


def _scene_bake(roll_deg, centre):
    """A ``scroll_sim.carrier``-shaped root: pure 0-centred roll, socket about ORIGIN.

    ``centre`` is the anchor's displacement from frame 0 in 1,000-px units (+y down); the socket
    is ``(cx - sy sin(roll), cy + sy cos(roll))`` exactly as ``kit7/scroll_sim.py`` L12-27.
    """
    sy = SCENE_SOCKET[1]
    out = []
    for deg, (cx, cy) in zip(roll_deg, centre, strict=True):
        r = math.radians(deg)
        out.append((cx - sy * math.sin(r), cy + sy * math.cos(r), SCENE_SOCKET[2], r))
    return out


SCENE_ROLL = [-0.993, -4.954, 3.949, 1.2, -2.5]  # kit7 range: roll near 0, no view roll
SCENE_CENTRE = [(0.0, 0.0), (0.004, -0.006), (-0.02, 0.011), (0.03, 0.0), (0.0, -0.015)]


def test_scene_bake_channels_have_no_view_degrees_offset():
    drive = _scene_bake(SCENE_ROLL, SCENE_CENTRE)
    tilt, hover, lateral = sm.skull_channels(drive)
    assert tilt == pytest.approx(SCENE_ROLL)  # never shifted by VIEW_DEGREES (-10.5)
    assert min(tilt) == pytest.approx(-4.954) and max(tilt) == pytest.approx(3.949)
    c0 = SCENE_CENTRE[0]
    assert lateral == pytest.approx([1000.0 * (c[0] - c0[0]) for c in SCENE_CENTRE], abs=1e-6)
    assert hover == pytest.approx([-1000.0 * (c[1] - c0[1]) for c in SCENE_CENTRE], abs=1e-6)


def test_scene_bake_is_not_read_with_the_engine_convention():
    drive = _scene_bake(SCENE_ROLL, SCENE_CENTRE)
    engine_tilt, _h, _l = sm.skull_channels_engine(drive)
    # the engine inverse subtracts VIEW_DEGREES (adds 10.5): the regression this guards against
    assert engine_tilt == pytest.approx([r - wl.VIEW_DEGREES for r in SCENE_ROLL])
    assert engine_tilt != pytest.approx(SCENE_ROLL)


def test_roll_agreement_catches_a_view_degrees_offset():
    drive = _scene_bake(SCENE_ROLL, SCENE_CENTRE)
    tilt, _h, _l = sm.skull_channels(drive)
    clr.check_roll_agreement(tilt, drive)  # a matching scene read passes
    shifted = [t - wl.VIEW_DEGREES for t in tilt]  # the d228dc69 mistake (+10.5 deg)
    with pytest.raises(ValueError, match="disagrees with the baked carrier roll"):
        clr.check_roll_agreement(shifted, drive)
    # an engine carrier legitimately carries VIEW_DEGREES on top of the tilt
    clr.check_roll_agreement(shifted, drive, roll_offset_deg=wl.VIEW_DEGREES)


def test_engine_carrier_roll_agreement_uses_the_view_offset():
    drive = ns.carrier(TILT, HOVER)
    tilt, _h, _l = sm.skull_channels_engine(drive)
    clr.check_roll_agreement(tilt, drive, roll_offset_deg=wl.VIEW_DEGREES)
    with pytest.raises(ValueError, match="disagrees"):
        clr.check_roll_agreement(tilt, drive)


def test_engine_channels_round_trip_the_carrier_with_lateral_and_no_clamp():
    drive = _carrier_with_side(TILT, HOVER, SIDE)
    tilt, hover, lateral = sm.skull_channels_engine(drive)
    assert tilt == pytest.approx(TILT)  # relative to the view roll, never added twice
    assert hover == pytest.approx(HOVER, abs=1e-6)
    assert lateral == pytest.approx(SIDE, abs=1e-6)


def test_engine_channels_zero_hover_at_nonzero_roll_stays_zero():
    drive = ns.carrier(TILT, [0.0] * len(TILT))
    _tilt, hover, lateral = sm.skull_channels_engine(drive)
    assert hover == pytest.approx([0.0] * len(TILT), abs=1e-6)
    assert lateral == pytest.approx([0.0] * len(TILT), abs=1e-6)


def test_engine_channels_pin_where_the_baked_carrier_pins():
    # what Rig.pin_at computes (socket_px + lateral) must equal the baked pin displacement
    drive = _carrier_with_side(TILT, HOVER, SIDE)
    tilt, hover, lateral = sm.skull_channels_engine(drive)
    sx0, sy0 = ns.socket_px(tilt[0], hover[0])
    for t, d in enumerate(drive):
        x, y = ns.socket_px(tilt[t], hover[t])
        x += lateral[t]
        assert x - (sx0 + lateral[0]) == pytest.approx(1000.0 * (d[0] - drive[0][0]), abs=1e-6)
        assert y - sy0 == pytest.approx(1000.0 * (d[1] - drive[0][1]), abs=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"socket": (0.08, 0.185, -0.08)}, "Rebake"),
        ({"fps": 24}, "Rebake"),
        ({"params": {**ns.PARAMS, "drag": 9.0}}, "Rebake"),
        ({"sig": "stale"}, "signature"),
        ({"move_pin": 0.01}, "not pinned"),
    ],
)
def test_stale_or_mismatched_bake_fails_closed(tmp_path, kwargs, match):
    bake = tmp_path / "scroll_motion.npz"
    _bake(bake, **kwargs)
    with pytest.raises(ValueError, match=match):
        sm.load(bake, META)


def test_v6_binding_without_parchment_is_rejected(tmp_path):
    bake = tmp_path / "scroll_motion.npz"
    _bake(bake)
    with pytest.raises(ValueError, match="v7 parchment binding"):
        sm.load(bake, {"layers": {"paper": {"hinge": [440.0, 862.0]}}})
